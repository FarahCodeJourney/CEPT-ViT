"""FixMatch, FlexMatch, Mean Teacher and FreeMatch-style baselines using CEPT per-seed manifests.

Full DINOv2 training (both backbone and classifier). This code is independent
from the CEPT pipeline and NEVER writes to its original experiment folder.
"""
from __future__ import annotations
import yaml
from cept_vit.seeds import selected_seeds, source_run
import argparse, copy, csv, hashlib, json, math, os, random, sys, time
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms as T

CLASSES = ('Background', 'Halophila', 'Posidonia', 'Amphibolis')
N_CLASSES = len(CLASSES)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def setting_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def make_transforms(size):
    # Weak augmentation: horizontal flip. Strong: weak + RandAugment.
    # Both paths follow identical normalization and image resolution.
    base = [T.Resize((size, size))]
    weak = T.Compose(base + [T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
    strong = T.Compose(base + [T.RandomHorizontalFlip(), T.RandAugment(num_ops=2, magnitude=10),
                               T.ToTensor(), T.Normalize(MEAN, STD)])
    eval_tx = T.Compose(base + [T.ToTensor(), T.Normalize(MEAN, STD)])
    return weak, strong, eval_tx


def locate(p, work_dir, override=None):
    """Resolve paths robustly across manifest variants; never silently skip a file."""
    path=Path(str(p))
    if path.is_file(): return path.resolve()
    candidates=[Path(work_dir)/path, Path(work_dir)/'images'/path,
                Path(work_dir)/'extracted'/path, Path(work_dir)/'photos'/path,
                Path(work_dir)/'photographs'/path]
    if override:
        base=Path(override)
        candidates=[base/path,base/path.name]+candidates
    for c in candidates:
        if c.is_file():return c.resolve()
    return None


def manifest(df, folder, work_dir, override=None, require_labels=False):
    if not Path(folder).is_file():raise FileNotFoundError(f'Missing CEPT manifest {folder}')
    df=pd.read_csv(folder)
    if 'image_path' not in df.columns:raise ValueError(f'{folder} missing image_path column. Columns: {list(df.columns)}')
    if 'sample_id' not in df.columns:raise ValueError(f'{folder} missing sample_id column: cannot verify shared sample identity')
    if df.sample_id.astype(str).duplicated().any():raise ValueError(f'Duplicate sample_id in {folder}')
    if require_labels and ('class_label' not in df or not set(df.class_label).issubset(CLASSES)):
        raise ValueError(f'Unexpected/missing class_label in {folder}')
    resolved=[];missing=[]
    for s in df.image_path:
        path=locate(s,work_dir,override)
        if path is None:
            missing.append(str(s));resolved.append(None)
        else:resolved.append(str(path))
    if missing:
        raise FileNotFoundError(f'{len(missing)} image paths missing for {folder}. First examples: {missing[:3]}. '
                                'Use --image-root if extracted images reside elsewhere.')
    df=df.copy();df['resolved_image_path']=resolved
    return df


def read_cept_run(work_dir, pct, seed, image_root=None, test=False, source=None):
    base=Path(source) if source is not None else Path(work_dir)/'results'/'whole_dinov2_vitb14'/f'pct{pct:02d}_seed{seed}'
    if not (base/'complete_val.json').exists():
        raise FileNotFoundError(f'CEPT validation run not completed: {base}/complete_val.json')
    # Read CEPT's exact selected labeled and unlabeled rows; do not redraw budgets.
    l=manifest(None,base/'labeled.csv',work_dir,image_root,require_labels=True)
    u=manifest(None,base/'unlabeled.csv',work_dir,image_root)
    v=manifest(None,base/'validation.csv',work_dir,image_root,require_labels=True)
    overlap=(set(l.sample_id)&set(u.sample_id))|(set(l.sample_id)&set(v.sample_id))|(set(u.sample_id)&set(v.sample_id))
    if overlap:raise RuntimeError('Labeled, unlabeled, validation manifests share sample IDs')
    for key,df in [('labeled',l),('unlabeled',u),('validation',v)]:
        if df.resolved_image_path.duplicated().any():raise RuntimeError(f'Duplicate image path within {key} manifest')
    for a,da,b,db in [('labeled',l,'unlabeled',u),('labeled',l,'validation',v),('unlabeled',u,'validation',v)]:
        if set(da.resolved_image_path)&set(db.resolved_image_path):raise RuntimeError(f'Overlapping file paths in {a}/{b}')
        if 'sha256' in da and 'sha256' in db and set(da.sha256.dropna())&set(db.sha256.dropna()):
            raise RuntimeError(f'Cross-split SHA256 overlap in {a}/{b}')
    if 'source_group' in l and 'source_group' in u and set(l.source_group)&set(u.source_group):
        raise RuntimeError('Labeled/unlabeled source groups overlap')
    if 'source_group' in v:
        for name,df in [('labeled',l),('unlabeled',u)]:
            if 'source_group' in df and set(df.source_group)&set(v.source_group):
                raise RuntimeError(f'{name}/validation source-group overlap')
    t=None
    if test:
        t=manifest(None,base/'test.csv',work_dir,image_root,require_labels=True)
        for name,df in [('labeled',l),('unlabeled',u),('validation',v)]:
            if set(df.sample_id)&set(t.sample_id):raise RuntimeError(f'{name} and test share sample IDs')
            if set(df.resolved_image_path)&set(t.resolved_image_path):raise RuntimeError(f'{name} and test share images')
            if 'sha256' in df and 'sha256' in t and set(df.sha256.dropna())&set(t.sha256.dropna()):
                raise RuntimeError(f'{name} and test share exact-content hashes')
    return base,l,u,v,t


class PhotoDataset(Dataset):
    def __init__(self, df, weak, strong=None, with_labels=True):
        self.df=df.reset_index(drop=True);self.weak=weak;self.strong=strong;self.with_labels=with_labels
        if with_labels:
            self.y=np.array([CLASSES.index(x) for x in self.df.class_label],dtype=np.int64)
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        with Image.open(self.df.iloc[i].resolved_image_path) as im:
            im=im.convert('RGB')
            if self.strong is None:
                x=self.weak(im)
            else:
                x=(self.weak(im),self.strong(im))
        if self.strong is not None:return (*x,int(i))
        return (x,int(self.y[i])) if self.with_labels else (x,int(i))


class DINOClassifier(nn.Module):
    def __init__(self, name, hidden, dropout, pretrained=True, smoke=False, image_size=224):
        super().__init__()
        if smoke:
            self.backbone=nn.Sequential(nn.Conv2d(3,8,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
            width=8
        else:
            import timm
            # Explicitly set the ViT input size. The pretrained timm DINOv2
            # variant is often registered at 518x518, while our CEPT-ViT
            # experiment consistently uses 224x224 photographs.
            # timm interpolates absolute positional embeddings when loading
            # pretrained checkpoints with a different image grid.
            self.backbone=timm.create_model(name,pretrained=pretrained,
                                            num_classes=0,img_size=image_size)
            width=self.backbone.num_features
        self.classifier=nn.Sequential(nn.Dropout(dropout),nn.Linear(width,hidden),nn.ReLU(),
                                     nn.Dropout(dropout),nn.Linear(hidden,N_CLASSES))
    def forward(self,x):return self.classifier(self.backbone(x))


class FlexThresholds:
    """FlexMatch curriculum pseudo-labeling (CPL) with warm-up denominator.

    selected_history holds each unlabeled index's most recent *accepted* class.
    -1 means the sample has never been accepted. Retention is historical, not the
    dynamic minibatch pseudo-target. Current minibatch selection uses current
    class adaptive confidence thresholds.
    """
    def __init__(self, n_unlabeled, n_classes=N_CLASSES, tau=.95, warmup=True):
        self.history=torch.full((n_unlabeled,),-1,dtype=torch.int64)
        self.classes=n_classes;self.tau=tau;self.warmup=warmup
    def thresholds(self):
        c=torch.bincount(self.history[self.history>=0],minlength=self.classes).float()
        denom=c.max().clamp(min=1.)
        if self.warmup:denom=torch.maximum(denom,(self.history<0).sum().float())
        beta=c/denom
        return self.tau*beta/(2.-beta).clamp_min(1e-6)
    def choose(self, ids, predicted, confidence):
        thresholds=self.thresholds().to(confidence.device)
        selected=confidence>=thresholds[predicted]
        if bool(selected.any()):
            self.history[ids[selected.cpu()]]=predicted[selected].detach().cpu()
        return selected, thresholds


class AdaptiveThresholds:
    """FreeMatch-inspired EMA global and class-wise thresholding (not full SAF)."""
    def __init__(self, n_classes=N_CLASSES, momentum=.99, initial_tau=.95):
        self.momentum=momentum
        self.global_tau=torch.tensor(float(initial_tau))
        self.p_model=torch.full((n_classes,),1./n_classes)
    @torch.no_grad()
    def choose(self, probabilities):
        p=probabilities.detach().float().cpu()
        m=self.momentum
        self.global_tau=m*self.global_tau+(1-m)*p.max(1).values.mean()
        self.p_model=m*self.p_model+(1-m)*p.mean(0)
        thresholds=(self.global_tau*self.p_model/self.p_model.max().clamp_min(1e-6)).to(probabilities.device)
        confidence,predicted=probabilities.float().max(1)
        return confidence>=thresholds[predicted],thresholds
    def state_dict(self):return dict(global_tau=self.global_tau,p_model=self.p_model)
    def load_state_dict(self,state):
        self.global_tau=state['global_tau'].cpu();self.p_model=state['p_model'].cpu()

@torch.no_grad()
def update_ema(teacher,student,decay):
    for k,old in teacher.state_dict().items():
        new=student.state_dict()[k]
        if old.is_floating_point():old.mul_(decay).add_(new,alpha=1.-decay)
        else:old.copy_(new)


def cycle_next(iterator,loader):
    try:return next(iterator),iterator
    except StopIteration:
        iterator=iter(loader)
        return next(iterator),iterator


def metrics(y,p):
    from sklearn.metrics import classification_report,accuracy_score,confusion_matrix
    report=classification_report(y,p,labels=list(range(N_CLASSES)),target_names=list(CLASSES),output_dict=True,zero_division=0)
    return {'accuracy':float(accuracy_score(y,p)), 'macro_f1':float(report['macro avg']['f1-score']),
            'balanced_accuracy':float(np.mean([report[x]['recall'] for x in CLASSES])),
            'classification_report':report,
            'confusion_matrix':confusion_matrix(y,p,labels=list(range(N_CLASSES))).tolist()}


@torch.no_grad()
def evaluate(model,loader,device,amp_dtype=None):
    model.eval();ys=[];ps=[];probs=[]
    for x,y in loader:
        x=x.to(device)
        with torch.autocast(device_type='cuda',dtype=amp_dtype,enabled=(device.type=='cuda' and amp_dtype is not None)):
            logits=model(x)
        prob=logits.softmax(1).float().cpu()
        ys.extend(y.tolist());ps.extend(prob.argmax(1).tolist());probs.extend(prob.tolist())
    return metrics(ys,ps),ys,ps,probs


def output_predictions(path, df, true_idx,pred_idx,probs):
    cols=['sample_id','image_path','class_label']
    out=df[cols].copy()
    out['predicted_class']=[CLASSES[i] for i in pred_idx]
    out['confidence']=[max(p) for p in probs]
    for i,cl in enumerate(CLASSES):out[f'prob_{cl}']=[p[i] for p in probs]
    out.to_csv(path,index=False)


def identity_payload(args,pct,seed,l,u,v):
    def fp(d):
        return hashlib.sha256(d[['sample_id','image_path','class_label']].to_csv(index=False).encode()).hexdigest()
    d=dict(method=args.method,pct=pct,seed=seed,model=args.model,epochs=args.epochs,
                steps_per_epoch=args.steps_per_epoch,batch_size=args.batch_size,mu=args.mu,
                lr=args.lr,weight_decay=args.weight_decay,warmup_steps=args.warmup_steps,
                tau=args.tau,lambda_u=args.lambda_u,hidden=args.hidden,dropout=args.dropout,
                image_size=args.image_size,pretrained=args.pretrained,seed_offset=args.seed_offset,
                source_l=fp(l),source_u=fp(u),source_v=fp(v),
                implementation='fixmatch-flexmatch-dinov2-input-size-v2')
    if args.method in ('mean_teacher','freematch_style'):
        d.update(implementation='mean-teacher-freematch-style-dinov2-v1',ema=args.ema_decay,adaptive_momentum=args.adaptive_momentum,mean_teacher_rampup=args.mean_teacher_rampup)
    return d


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,default=str),encoding='utf-8');tmp.replace(path)


def run_one(args,pct,seed,device):
    from sklearn.metrics import confusion_matrix
    original,l,u,v,t=read_cept_run(args.work_dir,pct,seed,args.image_root,test=args.final_test,source=source_run(args.cfg,pct,seed,args.historical))
    out=Path(args.out_dir or (('ssl_baseline_results' if args.method in ('fixmatch','flexmatch') else 'ssl_additional_results') if args.historical else str(Path(args.work_dir)/'ssl_results'/args.cfg['experiments']['run_tag'])))/args.method/f'pct{pct:02d}_seed{seed}'
    out.mkdir(parents=True,exist_ok=True)
    meta=identity_payload(args,pct,seed,l,u,v)
    fmeta=out/'experiment_identity.json'
    if fmeta.exists() and json.loads(fmeta.read_text())!=meta:
        raise RuntimeError(f'Configuration or input changed: {out}. Choose a NEW --out-dir; existing runs stay untouched.')
    if args.final_test and not (out/'complete_val.json').exists(): raise RuntimeError('Complete validation before test')
    if not fmeta.exists():write_json(fmeta,meta)
    final_file=out/('complete_test.json' if args.final_test else 'complete_val.json')
    # For test use the exact saved checkpoint from the validation run, not retraining.
    if final_file.exists():
        print('SKIP previously completed',out);return
    weak,strong,eval_tx=make_transforms(args.image_size)
    val_loader=DataLoader(PhotoDataset(v,eval_tx),batch_size=args.eval_batch_size,shuffle=False,num_workers=args.workers)
    if args.final_test:
        ckpt=out/'best.pt'
        if not ckpt.exists() or not (out/'complete_val.json').exists():
            raise RuntimeError(f'Validation training must complete before final test: {out}')
        state=torch.load(ckpt,map_location='cpu',weights_only=False)
        model=DINOClassifier(args.model,args.hidden,args.dropout,pretrained=False,smoke=args.smoke,image_size=args.image_size).to(device)
        model.load_state_dict(state['model'])
        test_loader=DataLoader(PhotoDataset(t,eval_tx),batch_size=args.eval_batch_size,shuffle=False,num_workers=args.workers)
        m,ys,ps,probs=evaluate(model,test_loader,device,torch.bfloat16 if (device.type=='cuda' and torch.cuda.is_bf16_supported()) else None)
        write_json(out/'metrics_test.json',m);output_predictions(out/'predictions_test.csv',t,ys,ps,probs)
        write_json(final_file,dict(identity=meta,accuracy=m['accuracy'],macro_f1=m['macro_f1']))
        print('TEST',args.method,pct,seed,'acc=',m['accuracy'],'macro-f1=',m['macro_f1'])
        return
    setting_seed(seed+args.seed_offset)
    labeled_loader=DataLoader(PhotoDataset(l,weak),batch_size=args.batch_size,shuffle=True,
                              num_workers=args.workers,drop_last=False)
    unlabeled_loader=DataLoader(PhotoDataset(u,weak,strong,with_labels=False),batch_size=args.batch_size*args.mu,
                                shuffle=True,num_workers=args.workers,drop_last=False)
    model=DINOClassifier(args.model,args.hidden,args.dropout,pretrained=args.pretrained,smoke=args.smoke,image_size=args.image_size).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    steps_total=args.epochs*args.steps_per_epoch
    schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda i:
        (i+1)/max(1,args.warmup_steps) if i<args.warmup_steps else
        .5*(1+math.cos(math.pi*(i-args.warmup_steps)/max(1,steps_total-args.warmup_steps))))
    amp_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type=='cuda' else None
    scaler=torch.amp.GradScaler('cuda',enabled=(device.type=='cuda' and amp_dtype==torch.float16))
    flex=FlexThresholds(len(u),tau=args.tau) if args.method=='flexmatch' else None
    adaptive=AdaptiveThresholds(momentum=args.adaptive_momentum,initial_tau=args.tau) if args.method=='freematch_style' else None
    teacher=copy.deepcopy(model).to(device) if args.method=='mean_teacher' else None
    if teacher is not None:
        teacher.eval()
        for param in teacher.parameters():param.requires_grad_(False)
    best=-1.;best_epoch=0;patience_count=0;start=0;best_state=None
    log_path=out/'history.csv';stats=[]
    last_checkpoint=out/'latest.pt'
    if last_checkpoint.exists():
        state=torch.load(last_checkpoint,map_location='cpu',weights_only=False)
        if state.get('identity')!=meta:raise RuntimeError(f'Checkpoint mismatch: {last_checkpoint}')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);schedule.load_state_dict(state['scheduler'])
        if scaler.is_enabled() and state.get('scaler'):scaler.load_state_dict(state['scaler'])
        if flex is not None:flex.history=state['flex_history']
        if teacher is not None:teacher.load_state_dict(state['teacher'])
        if adaptive is not None:adaptive.load_state_dict(state['adaptive'])
        start=state['epoch'];best=state['best'];best_epoch=state['best_epoch'];patience_count=state['patience_count']
        stats=state['history'];print(f'Resumed at epoch {start+1} / {args.epochs}',flush=True)
    t0=time.time()
    for epoch in range(start,args.epochs):
        model.train()
        liter=iter(labeled_loader);uiter=iter(unlabeled_loader)
        running=[];selected_n=0;total_u=0
        for step in range(args.steps_per_epoch):
            (x,y),liter=cycle_next(liter,labeled_loader)
            (uw,us,uids),uiter=cycle_next(uiter,unlabeled_loader)
            x=x.to(device);y=y.to(device);uw=uw.to(device);us=us.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=amp_dtype,enabled=amp_dtype is not None):
                with torch.no_grad():
                    if teacher is not None:
                        teacher.eval();logits_w=teacher(uw)
                    else:
                        was_training=model.training
                        model.eval();logits_w=model(uw);model.train(was_training)
                    probabilities=F.softmax(logits_w.float(),dim=1)
                    confidence,pseudo=probabilities.max(dim=1)
                    if flex is not None: mask,_=flex.choose(uids,pseudo,confidence)
                    elif adaptive is not None: mask,_=adaptive.choose(probabilities)
                    elif teacher is not None: mask=torch.ones_like(confidence,dtype=torch.bool)
                    else: mask=confidence>=args.tau
                x_logits=model(x)
                strong_logits=model(us)
                sup_loss=F.cross_entropy(x_logits,y)
                if teacher is not None:
                    strong_prob=F.softmax(strong_logits.float(),dim=1)
                    unsup_loss=F.mse_loss(strong_prob,probabilities,reduction='mean')
                    progress=min(1.,float(epoch+1)/max(1,args.mean_teacher_rampup))
                    weight=args.lambda_u*math.exp(-5.*(1.-progress)**2)
                    loss=sup_loss+weight*unsup_loss
                else:
                    unsup_vec=F.cross_entropy(strong_logits,pseudo,reduction='none')
                    unsup_loss=(unsup_vec*mask.to(unsup_vec.dtype)).mean()
                    loss=sup_loss+args.lambda_u*unsup_loss
            if not bool(torch.isfinite(loss)):raise FloatingPointError('Non-finite loss, aborting')
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();schedule.step()
            if teacher is not None:update_ema(teacher,model,args.ema_decay)
            running.append([loss.detach().item(),sup_loss.detach().item(),unsup_loss.detach().item()])
            selected_n+=mask.sum().item();total_u+=mask.numel()
        valm,_,_,_=evaluate(teacher if teacher is not None else model,val_loader,device,amp_dtype)
        row=dict(epoch=epoch+1,loss=float(np.mean([s[0] for s in running])),
                 supervised_loss=float(np.mean([s[1] for s in running])),
                 unsupervised_loss=float(np.mean([s[2] for s in running])),
                 pseudo_accept_rate=selected_n/max(1,total_u),
                 val_accuracy=valm['accuracy'],val_macro_f1=valm['macro_f1'],
                 lr=schedule.get_last_lr()[0],elapsed_sec=time.time()-t0)
        stats.append(row)
        pd.DataFrame(stats).to_csv(log_path,index=False)
        # select best checkpoint using validation macro-F1 (primary low-label metric)
        if valm['macro_f1']>best+1e-10:
            best=valm['macro_f1'];best_epoch=epoch+1;patience_count=0
            torch.save(dict(model={k:v.detach().cpu().clone() for k,v in (teacher if teacher is not None else model).state_dict().items()},
                            identity=meta,epoch=epoch+1),out/'best.pt')
        else:patience_count+=1
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=schedule.state_dict(),
                   scaler=scaler.state_dict() if scaler.is_enabled() else None,
                   flex_history=flex.history if flex is not None else None,
                   teacher=teacher.state_dict() if teacher is not None else None,
                   adaptive=adaptive.state_dict() if adaptive is not None else None,
                   identity=meta,epoch=epoch+1,best=best,best_epoch=best_epoch,
                   patience_count=patience_count,history=stats)
        torch.save(state,last_checkpoint.with_suffix('.tmp'))
        last_checkpoint.with_suffix('.tmp').replace(last_checkpoint)
        print(f'[{args.method} {pct}% seed {seed}] epoch {epoch+1}/{args.epochs} '
              f'val-acc={valm["accuracy"]:.4f} val-F1={valm["macro_f1"]:.4f} '
              f'accept={row["pseudo_accept_rate"]:.3f} loss={row["loss"]:.3f}',flush=True)
        if patience_count>=args.patience:
            print('Early stopping',flush=True);break
    state=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'])
    m,ys,ps,probs=evaluate(model,val_loader,device,amp_dtype)
    write_json(out/'metrics_val.json',m)
    output_predictions(out/'predictions_val.csv',v,ys,ps,probs)
    write_json(final_file,dict(identity=meta,best_epoch=best_epoch,accuracy=m['accuracy'],macro_f1=m['macro_f1'],
                               elapsed_sec=time.time()-t0))
    print('COMPLETED',args.method,pct,seed,m['accuracy'],m['macro_f1'],flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--method',choices=['fixmatch','flexmatch','mean_teacher','freematch_style','freematch','all'],default='all')
    ap.add_argument('--config',default='configs/experiment.yaml')
    ap.add_argument('--historical',action='store_true')
    ap.add_argument('--work-dir',default=None)
    ap.add_argument('--out-dir',default=None)
    ap.add_argument('--image-root',default=None)
    ap.add_argument('--percent',type=int,choices=[1,5,10],default=None)
    ap.add_argument('--seed',type=int,default=None)
    ap.add_argument('--seeds',type=int,nargs='+',default=None,help='Run selected seeds; mutually exclusive with --seed')
    ap.add_argument('--model',default='vit_base_patch14_dinov2.lvd142m')
    ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--steps-per-epoch',type=int,default=64)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--mu',type=int,default=3,help='unlabeled-to-labeled batch size ratio')
    ap.add_argument('--lr',type=float,default=3e-5)
    ap.add_argument('--weight-decay',type=float,default=.01)
    ap.add_argument('--warmup-steps',type=int,default=50)
    ap.add_argument('--tau',type=float,default=.95)
    ap.add_argument('--lambda-u',type=float,default=1.)
    ap.add_argument('--ema-decay',type=float,default=.999)
    ap.add_argument('--adaptive-momentum',type=float,default=.99)
    ap.add_argument('--mean-teacher-rampup',type=int,default=5)
    ap.add_argument('--hidden',type=int,default=256)
    ap.add_argument('--dropout',type=float,default=.25)
    ap.add_argument('--image-size',type=int,default=224)
    ap.add_argument('--eval-batch-size',type=int,default=32)
    ap.add_argument('--patience',type=int,default=8)
    ap.add_argument('--workers',type=int,default=0)
    ap.add_argument('--seed-offset',type=int,default=0)
    ap.add_argument('--final-test',action='store_true',help='Run once only, after validation protocol frozen')
    ap.add_argument('--pretrained',dest='pretrained',action='store_true',default=True)
    ap.add_argument('--no-pretrained',dest='pretrained',action='store_false')
    ap.add_argument('--smoke',action='store_true',help='Tiny CPU network; not a real SSL benchmark')
    ap.add_argument('--check-only',action='store_true',help='Validate CEPT manifests, image paths, and splits without training')
    ap.add_argument('--check-model',action='store_true',help='Real pretrained DINOv2 forward/backward at requested image size; no training')
    args=ap.parse_args()
    args.cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.work_dir is not None: args.cfg['paths']['work_dir']=args.work_dir
    args.work_dir=args.cfg['paths']['work_dir']
    if args.seed is not None and args.seeds is not None: ap.error('Choose --seed or --seeds')
    if args.method=='freematch': args.method='freematch_style'
    if args.historical and not args.check_only and not args.out_dir: ap.error('Historical training/evaluation requires an explicit NEW --out-dir; existing results are protected')
    if args.smoke and not args.check_model and not args.check_only and not args.out_dir: ap.error('Smoke requires separate --out-dir')
    if not (0<args.ema_decay<1 and 0<args.adaptive_momentum<1):ap.error('EMA coefficients must be in (0,1)')
    if args.batch_size<1 or args.mu<1 or args.steps_per_epoch<1 or args.epochs<1:ap.error('Batch sizes/steps/epochs must be >=1')
    if not args.smoke and args.image_size%14!=0:ap.error('DINOv2 ViT-B/14 image size must be divisible by 14 (e.g. 224)')
    device=torch.device('cpu' if args.smoke else 'cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda' and not args.smoke and not args.check_only:ap.error('Real ViT baseline requires CUDA; --smoke uses tiny CPU model')
    print('Device',device,'model',args.model,flush=True)
    if args.check_model:
        model=DINOClassifier(args.model,args.hidden,args.dropout,pretrained=args.pretrained,
                             smoke=args.smoke,image_size=args.image_size).to(device)
        expected=getattr(model.backbone.patch_embed,'img_size',None) if not args.smoke else None
        print('Model patch-embedding input size:',expected,flush=True)
        x=torch.randn(2,3,args.image_size,args.image_size,device=device)
        y=torch.tensor([0,1],device=device)
        model.train()
        amp=device.type=='cuda' and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
            logits=model(x)
            loss=F.cross_entropy(logits,y)
        assert logits.shape==(2,N_CLASSES),f'Unexpected output shape: {logits.shape}'
        loss.backward()
        print(f'PASS: pretrained DINOv2 input {args.image_size}x{args.image_size}, forward/backward; loss={loss.item():.4f}',flush=True)
        return
    selected = selected_seeds(args.cfg, args.seeds if args.seed is None else [args.seed], args.historical)
    for method in (['fixmatch','flexmatch','mean_teacher','freematch_style'] if args.method=='all' else [args.method]):
        args.method=method
        for pct in ([args.percent] if args.percent else [1,5,10]):
            for seed in selected:
                print(f'===== {method} {pct}% seed {seed} =====',flush=True)
                if args.check_only:
                    base,l,u,v,t=read_cept_run(args.work_dir,pct,seed,args.image_root,test=args.final_test,source=source_run(args.cfg,pct,seed,args.historical))
                    print(f'OK {method} {pct}% seed{seed}: labeled={len(l)} unlabeled={len(u)} validation={len(v)}'+
                          (f' test={len(t)}' if t is not None else ''),flush=True)
                else:
                    run_one(args,pct,seed,device)

if __name__=='__main__':main()

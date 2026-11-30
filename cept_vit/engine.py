"""Training, checkpointing, grouped pseudo-labeling and evaluation."""
from __future__ import annotations
import json,os,random,time,math,gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
from .data import ImageRecords,CLASSES,write_csv

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def save_json(obj,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.partial')
    tmp.write_text(json.dumps(obj,indent=2,default=float,allow_nan=False),encoding='utf-8')
    tmp.replace(p)

def device_for(cfg):
    preference=cfg['run'].get('device','auto')
    if preference=='cpu':return torch.device('cpu')
    if not torch.cuda.is_available():
        if cfg['model']['name']!='tiny_smoke':raise RuntimeError('CUDA unavailable. Install a compatible CUDA PyTorch build before production training.')
        return torch.device('cpu')
    return torch.device('cuda:0')

def make_loader(table,work,cfg,training,seed):
    workers=int(cfg['training']['workers'])
    return DataLoader(ImageRecords(table,work,cfg['data']['image_size'],training),
                      batch_size=int(cfg['training']['batch_size']),shuffle=training,
                      num_workers=workers,pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers>0,generator=torch.Generator().manual_seed(seed))

def train_model(model,tr,val,cfg,work,out,seed,role='reference',hp=None):
    """Restart incomplete stage from the beginning; never confuse best.pt with completed stage."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    set_seed(seed);device=device_for(cfg);model.to(device)
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=float((hp or {}).get('lr',cfg['training']['lr'])),
                            weight_decay=float(cfg['training']['weight_decay']))
    crit=nn.CrossEntropyLoss(label_smoothing=float(cfg['training']['label_smoothing']))
    precision=cfg['training'].get('precision','auto')
    amp=device.type=='cuda' and precision!='fp32'
    dtype=torch.bfloat16 if (amp and torch.cuda.is_bf16_supported() and precision!='fp16') else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=amp and dtype==torch.float16)
    training_loader=make_loader(tr,work,cfg,True,seed)
    validation_loader=make_loader(val,work,cfg,False,seed)
    if len(training_loader)==0 or len(validation_loader)==0:raise ValueError('Empty training or validation loader')
    epochs=int(cfg['training']['adapted_vit_epochs'] if role=='adapted' else cfg['training']['reference_vit_epochs'])
    patience=int(cfg['training']['patience']);accum=int(cfg['training']['grad_accum'])
    if accum<1:raise ValueError('grad_accum must be >=1')
    max_steps=cfg['training'].get('adapted_vit_max_steps') if role=='adapted' else None
    best_score=-1.0;best_epoch=0;bad=0;steps=0;rows=[];start=time.time()
    for epoch in range(1,epochs+1):
        model.train();optim.zero_grad(set_to_none=True)
        total,correct,loss_sum=0,0,0.
        for bi,(images,targets,_) in enumerate(training_loader):
            images=images.to(device,non_blocking=True);targets=targets.to(device,non_blocking=True)
            with torch.autocast(device_type=device.type,dtype=dtype,enabled=amp):
                logits=model(images);raw_loss=crit(logits,targets)
            scaler.scale(raw_loss/accum).backward()
            if (bi+1)%accum==0 or bi+1==len(training_loader):
                scaler.step(optim);scaler.update();optim.zero_grad(set_to_none=True);steps+=1
            total+=len(targets);correct+=int((logits.argmax(1)==targets).sum())
            loss_sum+=float(raw_loss.detach())*len(targets)
            if max_steps is not None and steps>=int(max_steps):break
        model.eval();vtotal=0;vcorrect=0;vloss_sum=0.
        with torch.inference_mode():
            for images,targets,_ in validation_loader:
                images=images.to(device);targets=targets.to(device)
                with torch.autocast(device_type=device.type,dtype=dtype,enabled=amp):
                    logits=model(images);loss=crit(logits,targets)
                vtotal+=len(targets);vcorrect+=int((logits.argmax(1)==targets).sum())
                vloss_sum+=float(loss)*len(targets)
        score=vcorrect/max(1,vtotal)
        rows.append(dict(epoch=epoch,train_loss=loss_sum/max(1,total),train_accuracy=correct/max(1,total),
                         val_loss=vloss_sum/max(1,vtotal),val_accuracy=score,optimizer_steps=steps))
        if score>best_score+1e-12:
            best_score=score;best_epoch=epoch;bad=0
            tmp=out/'best.partial'
            torch.save({'model':model.state_dict(),'epoch':epoch,'validation_accuracy':score},tmp)
            tmp.replace(out/'best.pt')
        else:bad+=1
        if bad>=patience or (max_steps is not None and steps>=int(max_steps)):break
    write_csv(pd.DataFrame(rows),out/'history.csv')
    summary=dict(epochs_completed=len(rows),best_epoch=best_epoch,best_validation_accuracy=best_score,
                 optimizer_steps=steps,train_size=len(tr),validation_size=len(val),
                 seconds=time.time()-start,device=str(device),precision=str(dtype) if amp else 'fp32')
    save_json(summary,out/'training_summary.json')
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return out/'best.pt'

def infer(model,table,cfg,work):
    model.eval();device=device_for(cfg);model.to(device)
    ds=table.reset_index(drop=True);rows=[]
    loader=make_loader(ds,work,cfg,False,0)
    with torch.inference_mode():
        for images,_,indices in loader:
            images=images.to(device,non_blocking=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,
                                enabled=device.type=='cuda' and torch.cuda.is_bf16_supported()):
                logits=model(images)
            probs=torch.softmax(logits.float(),dim=1).cpu().numpy()
            for i,prob in zip(indices.tolist(),probs):
                src=ds.iloc[i]
                row={k:src[k] for k in ('sample_id','parent_id','source_group','class_label','split')}
                row.update({f'prob_{c}':float(p) for c,p in zip(CLASSES,prob)})
                row['predicted_class']=CLASSES[int(prob.argmax())]
                row['confidence']=float(prob.max())
                rows.append(row)
    return pd.DataFrame(rows)

def top_q(predictions,q):
    if not 0<q<=1:raise ValueError('q must be in (0,1]')
    selected=[]
    for _,group in predictions.groupby('predicted_class'):
        n=max(1,int(math.floor(len(group)*q)))
        selected.append(group.sort_values(['confidence','sample_id'],ascending=[False,True]).head(n))
    return pd.concat(selected,ignore_index=True) if selected else predictions.iloc[0:0].copy()

def metrics(pred,level='photo'):
    if pred.empty:raise ValueError('Empty predictions')
    if level=='photo':
        cols=[f'prob_{c}' for c in CLASSES]
        grouped=pred.groupby('parent_id',sort=True)
        agg=grouped[cols].mean()
        actual=grouped.class_label.agg(lambda x:sorted(x.value_counts()[x.value_counts()==x.value_counts().max()].index)[0]).tolist()
        predicted=[CLASSES[k] for k in agg.to_numpy().argmax(axis=1)]
    else:actual=pred.class_label.tolist();predicted=pred.predicted_class.tolist()
    return dict(n=len(actual),accuracy=float(accuracy_score(actual,predicted)),
                macro_f1=float(f1_score(actual,predicted,labels=CLASSES,average='macro',zero_division=0)),
                confusion_matrix=confusion_matrix(actual,predicted,labels=CLASSES).tolist(),
                classification_report=classification_report(actual,predicted,labels=CLASSES,output_dict=True,zero_division=0))

def save_predictions(pred,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_csv(pred,out/'predictions.csv')
    m={'sample':metrics(pred,'sample'),'photograph':metrics(pred,'photo')}
    save_json(m,out/'metrics.json');return m

def ensemble_predictions(cfg,fold_paths,unlabeled,work,hp):
    from .models import load_checkpoint
    all_prob=None;accum_sq=None
    cols=[f'prob_{c}' for c in CLASSES];last=None
    for fp in fold_paths:
        model=load_checkpoint(cfg,fp,role='reference',hp=hp)
        result=infer(model,unlabeled,cfg,work)
        values=result[cols].to_numpy(dtype=np.float64)
        if all_prob is None:
            all_prob=np.zeros_like(values);accum_sq=np.zeros_like(values)
        all_prob+=values;accum_sq+=values**2;last=result
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    if not fold_paths:raise ValueError('No teacher folds')
    probs=all_prob/len(fold_paths)
    variances=np.maximum(0,accum_sq/len(fold_paths)-probs**2)
    last[cols]=probs
    last['predicted_class']=[CLASSES[i] for i in probs.argmax(1)]
    last['confidence']=probs.max(1)
    last['entropy']=-(probs*np.log(np.clip(probs,1e-12,1))).sum(1)
    last['ensemble_disagreement_std']=np.sqrt(variances)[np.arange(len(probs)),probs.argmax(1)]
    return last

"""End-to-end experiment orchestration and resumable stage execution."""
from __future__ import annotations
import copy,hashlib,json,os,random,time,gc,secrets,re
from pathlib import Path
import pandas as pd
import torch
from .data import (prepare,create_samples,assert_source_independence,choose_budgets,
                   grouped_folds,grouped_hpo_split,write_csv,CLASSES)
from .models import make_model,load_checkpoint,extract_reference_backbone
from .engine import (set_seed,train_model,infer,top_q,metrics,save_predictions,
                     ensemble_predictions,save_json,device_for)

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()

def resolve_experiment_seeds(cfg):
    from .seeds import resolve_seeds
    exp=cfg['experiments']
    if exp.get('seed_mode','manual')!='auto': return exp['seeds']
    exp['seeds']=resolve_seeds(cfg['paths']['work_dir'],exp['run_tag'],int(exp['seed_count']))
    return exp['seeds']


def results_base(cfg):
    base = Path(cfg['paths']['work_dir']) / 'results' / f"{cfg['data']['representation']}_dinov2_vitb14"
    tag = cfg['experiments'].get('run_tag')
    if tag:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', str(tag)):
            raise ValueError('Invalid experiments.run_tag')
        base = base / tag
    return base


def preparation_fingerprint(cfg):
    raw=Path(cfg['paths']['raw_zip_dir'])
    zipinfo=sorted((p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in raw.glob('*.zip'))
    return digest(dict(preparation_policy='exact_dedupe_preserve_test_v1',raw_dir=str(raw.resolve()),zips=zipinfo,
                       validation_fraction=cfg['data']['validation_fraction'],
                       split_seed=cfg['data']['split_seed'],source_regex=cfg['data'].get('source_regex')))

def prepare_study(cfg):
    root=Path(cfg['paths']['work_dir']);manifest=root/'manifests'/'photographs.csv';state=root/'manifests'/'preparation_identity.json'
    fp=preparation_fingerprint(cfg)
    if manifest.exists():
        if not state.exists() or json.loads(state.read_text())['fingerprint']!=fp:
            raise RuntimeError('ZIP contents/path, source grouping or validation split changed: choose a NEW work_dir.')
        df=pd.read_csv(manifest)
    else:
        df,report=prepare(cfg['paths']['raw_zip_dir'],root,cfg['data']['validation_fraction'],
                          cfg['data']['split_seed'],cfg['data'].get('source_regex'))
        save_json(report,root/'manifests'/'dataset_report.json')
        save_json({'fingerprint':fp},state)
    return df

def preflight(cfg,table):
    resolve_experiment_seeds(cfg)
    import shutil
    assert_source_independence(table)
    issues=[]
    # Exact-content integrity checks are fatal: source-group disjointness alone is insufficient.
    if 'sha256' in table.columns:
        hashes_by_split=table.groupby('sha256')['split'].nunique()
        crossings=int((hashes_by_split>1).sum())
        if crossings:issues.append(f'FATAL: {crossings} exact-content groups cross dataset splits')
        development=table[table.split!='test']
        # Patch representation legitimately generates multiple samples from one parent;
        # check distinct source photographs, not all patches, for within-dev duplicates.
        if 'parent_id' in development.columns:
            dev_unique=development.drop_duplicates('parent_id')
        else:dev_unique=development
        repeats=int(dev_unique.sha256.duplicated().sum())
        if repeats:issues.append(f'FATAL: {repeats} redundant original-content photographs remain in development')
    else:issues.append('FATAL: no SHA256 column to audit content independence')
    counts={s:table[table.split==s].source_group.nunique() for s in ('train','val','test')}
    if min(counts.values())<1:issues.append('FATAL: an empty train, validation or test split')
    for pct in cfg['experiments']['percentages']:
        for seed in cfg['experiments']['seeds']:
            labeled,unlabeled=choose_budgets(table,int(seed),int(pct))
            per_class=labeled.groupby('class_label').source_group.nunique().reindex(CLASSES,fill_value=0).to_dict()
            print(f'Budget {pct}% seed={seed}: labeled source groups {len(set(labeled.source_group))}, counts {per_class}')
            if min(per_class.values())<int(cfg['training']['folds']):
                issues.append(f'FATAL: {pct}% seed={seed}: fewer than {cfg["training"]["folds"]} labeled photo groups in one class')
            if set(labeled.source_group)&set(unlabeled.source_group):issues.append('FATAL: labeled/unlabeled overlap')
    print('Groups per split:',counts)
    if cfg['model']['name']!='tiny_smoke':
        if not torch.cuda.is_available():issues.append('FATAL: CUDA is unavailable for production DINOv2')
        else:
            props=torch.cuda.get_device_properties(0)
            print('GPU:',props.name,'VRAM GiB:',round(props.total_memory/(1024**3),2),
                  'BF16 supported:',torch.cuda.is_bf16_supported())
    print('Free disk GiB:',round(shutil.disk_usage(cfg['paths']['work_dir']).free/1024**3,2))
    if 'source_id_parsed' in table and not bool(table.source_id_parsed.all()):
        issues.append('WARNING: one or more source IDs used class+filename fallback; cross-class source identity may be uncertain')
    print('Preflight issues:',issues)
    save_json({'groups_per_split':counts,'issues':issues},Path(cfg['paths']['work_dir'])/'manifests'/'preflight_report.json')
    if any(x.startswith('FATAL') for x in issues):raise RuntimeError('Preflight failed; fix FATAL issues')
    return issues

def run_identity(cfg,table,seed,pct,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    fp=digest(dict(config=cfg,seed=seed,pct=pct,
                   samples=hashlib.sha256(table[['sample_id','source_group','split']].to_csv(index=False).encode()).hexdigest()))
    path=out/'identity.json'
    if path.exists() and json.loads(path.read_text())['fingerprint']!=fp:
        raise RuntimeError(f'Configuration or dataset changed for {out}; use a new output/work directory')
    if not path.exists():save_json({'fingerprint':fp},path)
    return fp

def fit_or_reuse(cfg,train_table,val_table,work,out,seed,role,hp,reference_backbone=None):
    out=Path(out);p=out/'best.pt'
    if p.exists() and (out/'training_summary.json').exists() and (out/'history.csv').exists():return p
    set_seed(seed)
    model=make_model(cfg,role=role,hp=hp,backbone_weights=reference_backbone,pretrained=role=='reference')
    return train_model(model,train_table,val_table,cfg,work,out,seed,role=role,hp=hp)

def hyperparameters(cfg,labeled,work,out,seed):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    p=out/'best_hp.json'
    if p.exists():return json.loads(p.read_text())
    n=int(cfg['training']['hpo_trials'])
    if n==0:
        hp=dict(lr=float(cfg['training']['lr']),hidden=int(cfg['model']['hidden']),dropout=float(cfg['model']['dropout']))
        save_json(hp,p);return hp
    import optuna
    labeled=labeled.reset_index(drop=True)
    tr_idx,val_idx=grouped_hpo_split(labeled,seed)
    training=labeled.iloc[tr_idx].copy();validation=labeled.iloc[val_idx].copy()
    def objective(trial):
        hp={'lr':trial.suggest_float('lr',1e-5,5e-4,log=True),
            'hidden':trial.suggest_categorical('hidden',[128,256,512]),
            'dropout':trial.suggest_float('dropout',.1,.5)}
        local=copy.deepcopy(cfg)
        local['training']['reference_vit_epochs']=int(cfg['training']['hpo_epochs'])
        pred_path=fit_or_reuse(local,training,validation,work,out/f'trial_{trial.number:03d}',seed+1000+trial.number,'reference',hp)
        summary=json.loads((pred_path.parent/'training_summary.json').read_text())
        return summary['best_validation_accuracy']
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective,n_trials=n)
    hp=dict(study.best_params)
    write_csv(study.trials_dataframe(),out/'trials.csv')
    save_json(hp,p);return hp

def evaluate_or_reuse(cfg,checkpoint,role,hp,table,work,out):
    out=Path(out);predpath=out/'predictions.csv';metpath=out/'metrics.json'
    if predpath.exists() and metpath.exists():return pd.read_csv(predpath)
    model=load_checkpoint(cfg,checkpoint,role=role,hp=hp)
    pred=infer(model,table,cfg,work);save_predictions(pred,out)
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return pred

def run_one(cfg,samples,seed,pct,final_test=False):
    root=Path(cfg['paths']['work_dir'])
    path=results_base(cfg)/f'pct{pct:02d}_seed{seed}'
    ident=run_identity(cfg,samples,seed,pct,path)
    # Full-done cache is separate for validation and optional final test.
    done=path/('complete_test.json' if final_test else 'complete_val.json')
    if done.exists() and json.loads(done.read_text()).get('fingerprint')==ident and (path/('results_test.json' if final_test else 'results_val.json')).exists():
        print('SKIP completed',path)
        return json.loads((path/('results_test.json' if final_test else 'results_val.json')).read_text())
    if final_test:
        if not (path/'complete_val.json').exists(): raise RuntimeError('Complete validation before test')
        stages=[path/'reference_vit', *list((path/'adapted_vit').glob('*/'))]
        for stage in stages:
            if not (stage/'best.pt').exists(): raise FileNotFoundError(stage/'best.pt')
        # Check all expected stages below before any fit_or_reuse can train.
    labeled,unlabeled=choose_budgets(samples,seed,pct)
    val=samples[samples.split=='val'].copy();test=samples[samples.split=='test'].copy()
    for group,part in [('labeled',labeled),('unlabeled',unlabeled),('validation',val),('test',test)]:write_csv(part,path/f'{group}.csv')
    save_json(dict(seed=seed,label_budget_pct=pct,labeled_photographs=int(labeled.source_group.nunique()),
                   unlabeled_photographs=int(unlabeled.source_group.nunique()),
                   labeled_samples=len(labeled),unlabeled_samples=len(unlabeled)),path/'budget.json')
    if final_test:
        expected=['labeled_only'] if cfg['experiments']['labeled_only'] else []
        qs=list(cfg['experiments']['adapted_vit_q_primary'])
        if pct==min(cfg['experiments']['percentages']): qs+=cfg['experiments']['adapted_vit_q_low_budget']
        expected += [f'q{round(float(q)*100):02d}' for q in qs]
        stages=[path/'reference_vit']+[path/'ensemble_teacher'/'folds'/f'fold_{i}' for i in range(1,int(cfg['training']['folds'])+1)]+[path/'adapted_vit'/k for k in expected]
        for stage in stages:
            for filename in ('best.pt','history.csv','training_summary.json'):
                if not (stage/filename).is_file(): raise FileNotFoundError(stage/filename)
        if not (path/'hpo'/'best_hp.json').is_file(): raise FileNotFoundError(path/'hpo'/'best_hp.json')
    hpo=hyperparameters(cfg,labeled,root,path/'hpo',seed)
    reference_path=fit_or_reuse(cfg,labeled,val,root,path/'reference_vit',seed+5000,'reference',hpo)
    if os.environ.get('CEPT_INJECT_FAILURE_AFTER_REFERENCE')=='1':
        raise RuntimeError('INJECTED INTERRUPTION: completed Reference checkpoint; safe to re-run command')
    validation=evaluate_or_reuse(cfg,reference_path,'reference',hpo,val,root,path/'reference_vit'/'validation')
    reference_scores={'val':metrics(validation,'photo')}
    if final_test:
        pred=evaluate_or_reuse(cfg,reference_path,'reference',hpo,test,root,path/'reference_vit'/'test')
        reference_scores['test']=metrics(pred,'photo')
    # Reference teacher diagnostic; true labels do not affect predictions or selection.
    teacher_dir=path/'ensemble_teacher';teacher_dir.mkdir(parents=True,exist_ok=True)
    single=teacher_dir/'single_reference_unlabeled.csv'
    if not single.exists():
        ref=load_checkpoint(cfg,reference_path,'reference',hpo)
        write_csv(infer(ref,unlabeled,cfg,root),single);del ref;gc.collect()
    folds=grouped_folds(labeled.reset_index(drop=True),int(cfg['training']['folds']),seed)
    foldpaths=[]
    for n,(ti,vi) in enumerate(folds,1):
        tr=labeled.reset_index(drop=True).iloc[ti].copy()
        hold=labeled.reset_index(drop=True).iloc[vi].copy()
        foldpaths.append(fit_or_reuse(cfg,tr,hold,root,teacher_dir/'folds'/f'fold_{n}',seed+100+n,'reference',hpo))
    pp=teacher_dir/'ensemble_unlabeled.csv'
    if pp.exists():pseudo=pd.read_csv(pp)
    else:
        pseudo=ensemble_predictions(cfg,foldpaths,unlabeled,root,hpo)
        write_csv(pseudo,pp)
    qa={}
    for q in cfg['experiments']['pseudo_q_analysis']:
        q=float(q);s=top_q(pseudo,q)
        write_csv(s,teacher_dir/f'selected_q{round(q*100):02d}.csv')
        # This diagnostic uses source labels only AFTER selection; selection never uses true classes.
        qa[str(q)]=dict(selected=len(s),retrospective_accuracy=float((s.predicted_class==s.class_label).mean()))
    conditions=[('labeled_only',None)] if cfg['experiments']['labeled_only'] else []
    qs=[float(q) for q in cfg['experiments']['adapted_vit_q_primary']]
    if pct==min(cfg['experiments']['percentages']):
        qs=sorted(set(qs+[float(q) for q in cfg['experiments']['adapted_vit_q_low_budget']]))
    conditions += [(f'q{round(q*100):02d}',q) for q in qs]
    backbone=extract_reference_backbone(reference_path)
    adapted_scores={}
    for label,q in conditions:
        if q is None:adapted_training=labeled.copy()
        else:
            selection=top_q(pseudo,q)
            # Join true raw images only by IDs, then replace their TARGET with the predicted pseudo-class.
            pool=unlabeled.set_index('sample_id',drop=False)
            chosen=pool.loc[selection.sample_id.tolist()].reset_index(drop=True).copy()
            chosen['class_label']=selection.predicted_class.tolist()
            adapted_training=pd.concat([labeled,chosen],ignore_index=True)
        assert not set(adapted_training.source_group)&set(val.source_group)
        assert not set(adapted_training.source_group)&set(test.source_group)
        folder=path/'adapted_vit'/label
        write_csv(adapted_training,folder/'training_manifest.csv')
        adapted_path=fit_or_reuse(cfg,adapted_training,val,root,folder,seed+6000,'adapted',hpo,backbone)
        pred=evaluate_or_reuse(cfg,adapted_path,'adapted',hpo,val,root,folder/'validation')
        adapted_scores[label]={'val':metrics(pred,'photo')}
        if final_test:
            pred=evaluate_or_reuse(cfg,adapted_path,'adapted',hpo,test,root,folder/'test')
            adapted_scores[label]['test']=metrics(pred,'photo')
    result={'label_pct':pct,'seed':seed,'reference_vit':reference_scores,
            'adapted_vit':adapted_scores,'pseudo_label_quality':qa}
    resultpath=path/('results_test.json' if final_test else 'results_val.json')
    save_json(result,resultpath);save_json({'fingerprint':ident},done)
    return result

def run_all(cfg,seed_filter=None,pct_filter=None,final_test=False):
    resolve_experiment_seeds(cfg)
    df=prepare_study(cfg)
    samples=create_samples(df,cfg['paths']['work_dir'],cfg['data'])
    preflight(cfg,samples)
    seeds=[int(x) for x in cfg['experiments']['seeds'] if seed_filter is None or int(x)==seed_filter]
    pcts=[int(x) for x in cfg['experiments']['percentages'] if pct_filter is None or int(x)==pct_filter]
    if not seeds or not pcts:raise ValueError('No matching seed/percent in configuration')
    results=[]
    base=results_base(cfg)
    for pct in pcts:
        for seed in seeds:
            print(f'\n===== {pct}% labels; seed {seed} =====',flush=True)
            result=run_one(cfg,samples,seed,pct,final_test=final_test)
            results.append(result)
            name='test' if final_test else 'val'
            rows=[]
            for result_file in sorted(base.glob(f'pct*_seed*/results_{name}.json')):
                r=json.loads(result_file.read_text())
                row=dict(label_pct=r['label_pct'],seed=r['seed'],reference_accuracy=r['reference_vit'][name]['accuracy'],
                         reference_macro_f1=r['reference_vit'][name]['macro_f1'])
                for kind,sc in r['adapted_vit'].items():
                    row[f'{kind}_accuracy']=sc[name]['accuracy']
                    row[f'{kind}_macro_f1']=sc[name]['macro_f1']
                rows.append(row)
            write_csv(pd.DataFrame(rows),base/f'summary_{name}.csv')
    return results

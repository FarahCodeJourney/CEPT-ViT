"""CEPT-ViT DINOv2: single-Teacher Top-Q30 Adapted ViT ablation.

Run from original CEPT_ViT_DINOv2 training project, with cept_vit/ package and
study_data_deduplicated/{manifests,extracted,results} present.

This script does NOT rerun Reference ViT, Teacher folds, HPO, or alter the existing
results. It trains only a fresh adapted head for each chosen seed, starting from
its already-trained Reference backbone. No test-set evaluation is performed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml
from cept_vit.seeds import selected_seeds, source_run

from cept_vit.engine import top_q, metrics
from cept_vit.data import write_csv
from cept_vit.models import extract_reference_backbone
from cept_vit.runner import fit_or_reuse, evaluate_or_reuse


def arg_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical",action="store_true")
    p.add_argument('--config',default='configs/experiment.yaml')
    p.add_argument('--percent',type=int,default=1)
    p.add_argument('--seeds',type=int,nargs='+',default=None)
    p.add_argument('--workers',type=int,default=None,help='Optional DataLoader worker override; use 0 on Windows if necessary')
    p.add_argument('--check-only',action='store_true',help='Validate inputs and print plan without training')
    return p


def require(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing required file: {path}')
    return path


def assert_unique_ids(table, label):
    if table.sample_id.duplicated().any():
        raise ValueError(f'Duplicate sample IDs in {label}')


def run():
    args=arg_parser().parse_args()
    config_path=require(Path(args.config))
    cfg=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    root=Path(cfg['paths']['work_dir'])
    if not root.is_dir():
        raise FileNotFoundError(f'Work dir not found: {root}; run on the original training PC or restore the full extracted image dataset')
    main_results=root/'results'/f'{cfg["data"]["representation"]}_dinov2_vitb14'
    if not main_results.is_dir():
        raise FileNotFoundError(f'Experiment results not found: {main_results}')
    # Keep outputs in same work_dir so ImageRecords can resolve relative image paths.
    ablation_base=root/'ablations'/'single_teacher_q30'
    if not args.historical: ablation_base=ablation_base/cfg["experiments"]["run_tag"]
    if args.workers is not None:
        cfg['training']['workers']=args.workers
    if cfg['data']['representation']!='whole':
        raise ValueError('This script is designed and audited for whole-image representation.')
    print('Using config:',config_path)
    print('Image work directory:',root)
    print('Original results:',main_results)
    print('New ablation outputs:',ablation_base)
    print('DataLoader workers:',cfg['training']['workers'])
    print('Adapted epochs:',cfg['training']['adapted_vit_epochs'])
    print('Test evaluation: DISABLED (validation only)')
    overview=[]
    if args.historical and not args.check_only: raise RuntimeError("Historical training is locked; use a new campaign")
    args.seeds=selected_seeds(cfg,args.seeds,args.historical)
    for seed in args.seeds:
        source=source_run(cfg,args.percent,seed,args.historical)
        reference=require(source/'reference_vit'/'best.pt')
        hp_file=require(source/'hpo'/'best_hp.json')
        single_file=require(source/'ensemble_teacher'/'single_reference_unlabeled.csv')
        labeled_file=require(source/'labeled.csv')
        unlabeled_file=require(source/'unlabeled.csv')
        val_file=require(source/'validation.csv')
        reference_hp=json.loads(hp_file.read_text())
        single=pd.read_csv(single_file)
        labeled=pd.read_csv(labeled_file)
        unlabeled=pd.read_csv(unlabeled_file)
        val=pd.read_csv(val_file)
        for df,name in [(single,'single teacher'),(labeled,'labeled'),(unlabeled,'unlabeled'),(val,'validation')]:
            assert_unique_ids(df,name)
        if set(single.sample_id)!=set(unlabeled.sample_id):
            raise ValueError(f'Seed {seed}: single Teacher predictions do not match full unlabeled pool')
        if set(labeled.sample_id)&set(unlabeled.sample_id):
            raise ValueError(f'Seed {seed}: labeled/unlabeled IDs overlap')
        if set(labeled.source_group)&set(val.source_group) or set(unlabeled.source_group)&set(val.source_group):
            raise ValueError(f'Seed {seed}: development/validation source group overlap')
        original_truth=unlabeled.set_index('sample_id').class_label
        aligned=single.set_index('sample_id').loc[original_truth.index]
        if not (aligned.class_label==original_truth).all():
            raise ValueError(f'Seed {seed}: saved single Teacher class_label differs from original unlabeled.csv')
        if not set(single.split)=={'train'}:
            raise ValueError(f'Seed {seed}: nontrain pseudo-label predictions found')
        selected=top_q(single,0.30)
        chosen=unlabeled.set_index('sample_id',drop=False).loc[selected.sample_id].reset_index(drop=True).copy()
        # Replace target with teacher prediction *after* selection, exactly as runner.py.
        chosen['class_label']=selected.predicted_class.to_numpy()
        training=pd.concat([labeled,chosen],ignore_index=True)
        assert_unique_ids(training,'combined adaptation training data')
        folder=ablation_base/f'pct{args.percent:02d}_seed{seed}'
        prior=folder/'ablation_identity.json'
        identity={'percent':args.percent,'seed':seed,'config':str(config_path.resolve()),
                  'hpo':reference_hp,'reference_checkpoint':str(reference.resolve()),
                  'reference_checkpoint_bytes':reference.stat().st_size,
                  'single_csv':str(single_file.resolve()),'single_csv_bytes':single_file.stat().st_size,
                  'adapted_epochs':cfg['training']['adapted_vit_epochs'],
                  'patience':cfg['training']['patience'],'batch_size':cfg['training']['batch_size'],
                  'workers':cfg['training']['workers'],'lr':reference_hp.get('lr'),
                  'weight_decay':cfg['training']['weight_decay'],
                  'label_smoothing':cfg['training']['label_smoothing'],
                  'selected_ids':sorted(selected.sample_id.tolist()),
                  'selected_labels':selected.set_index('sample_id').loc[sorted(selected.sample_id),'predicted_class'].tolist()}
        if prior.exists() and json.loads(prior.read_text()) != identity:
            raise RuntimeError(f'Existing ablation settings changed for {folder}. Preserve prior run and use a fresh ablation directory.')
        row={'percent':args.percent,'seed':seed,'labeled':len(labeled),'selected':len(selected),
             'correct_selected_for_audit_only':int((selected.predicted_class==selected.class_label).sum()),
             'training_size':len(training),'ablation_dir':str(folder)}
        overview.append(row)
        print(f'\nSeed {seed}: {len(labeled)} labeled + {len(selected)} single-Teacher Q30 = {len(training)} training photos')
        if args.check_only:
            continue
        folder.mkdir(parents=True,exist_ok=True)
        # Avoid modifying original training manifests, models, and stage caches.
        if not prior.exists():
            prior.write_text(json.dumps(identity,indent=2),encoding='utf-8')
        write_csv(selected,folder/'selected_single_q30.csv')
        write_csv(training,folder/'training_manifest.csv')
        backbone=extract_reference_backbone(reference)
        adapted_ckpt=fit_or_reuse(cfg,training,val,root,folder,seed+6000,'adapted',reference_hp,backbone)
        pred=evaluate_or_reuse(cfg,adapted_ckpt,'adapted',reference_hp,val,root,folder/'validation')
        result=metrics(pred,'photo')
        row['val_accuracy_pct']=100*result['accuracy']
        row['val_macro_f1']=result['macro_f1']
        (folder/'results_val.json').write_text(json.dumps({'percent':args.percent,'seed':seed,'condition':'single_reference_q30',
                                                            'val':result},indent=2),encoding='utf-8')
        print(f'  Validation accuracy: {row["val_accuracy_pct"]:.2f}% | Macro-F1: {row["val_macro_f1"]:.4f}')
    if not args.check_only:
        write_csv(pd.DataFrame(overview),ablation_base/f'summary_pct{args.percent:02d}_val.csv')
        print('\nWrote:',ablation_base/f'summary_pct{args.percent:02d}_val.csv')
    else:
        print('\nCheck-only passed. No training performed, no output files modified.')

if __name__=='__main__':
    run()

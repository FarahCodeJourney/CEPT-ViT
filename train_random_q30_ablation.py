"""CEPT-ViT: random-within-predicted-class Q30 selection ablation.

Run in the ORIGINAL full DINOv2 project alongside run.py. Uses saved ensemble
predictions, the same number of selected pseudo-labels per predicted class as
Top-Q30, the same Reference backbone, HPO and adaptation training procedure.

It trains ONLY the Adapted ViT classifier, not the Reference or Teacher folds.
Labels from the original dataset are used ONLY for post-selection auditing;
never for selecting samples or for adaptation targets.
No test-set evaluation is performed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from cept_vit.seeds import selected_seeds, source_run

from cept_vit.data import write_csv
from cept_vit.engine import top_q, metrics
from cept_vit.models import extract_reference_backbone
from cept_vit.runner import fit_or_reuse, evaluate_or_reuse


def require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")
    return path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def random_classwise_q(predictions: pd.DataFrame, q: float, selection_seed: int) -> pd.DataFrame:
    """Uniform without-replacement selection, exact per-predicted-class Top-Q counts.

    No confidence or true label is used to choose images.
    """
    rng = np.random.default_rng(selection_seed)
    groups = []
    for predicted_class, group in predictions.groupby('predicted_class', sort=True):
        n = max(1, int(math.floor(len(group) * q)))
        # Sorting first gives same draw independent of saved CSV row ordering.
        ordered = group.sort_values('sample_id', kind='stable').reset_index(drop=True)
        selected_positions = rng.choice(len(ordered), size=n, replace=False)
        groups.append(ordered.iloc[np.sort(selected_positions)].copy())
    if not groups:
        raise ValueError('No pseudo-label predictions')
    return pd.concat(groups, ignore_index=True)


def verify_input_tables(labeled, unlabeled, validation, preds, seed):
    for name, t in [('labeled', labeled), ('unlabeled', unlabeled),
                    ('validation', validation), ('ensemble', preds)]:
        if t['sample_id'].isna().any() or t['sample_id'].duplicated().any():
            raise ValueError(f'{seed}: missing or duplicate IDs in {name}')
    if set(preds.sample_id) != set(unlabeled.sample_id):
        raise ValueError(f'{seed}: Teacher predictions and unlabeled pool do not have the same IDs')
    if not (preds.set_index('sample_id').loc[unlabeled.sample_id, 'class_label'].to_numpy()
            == unlabeled['class_label'].to_numpy()).all():
        raise ValueError(f'{seed}: Teacher CSV source labels differ from unlabeled manifest')
    if set(preds['split']) != {'train'}:
        raise ValueError(f'{seed}: Teacher prediction contains nontraining examples')
    if set(labeled.sample_id) & set(unlabeled.sample_id):
        raise ValueError(f'{seed}: labeled and unlabeled overlap')
    if (set(labeled.source_group) | set(unlabeled.source_group)) & set(validation.source_group):
        raise ValueError(f'{seed}: training and validation source groups overlap')
    if not {'predicted_class', 'confidence', 'class_label'}.issubset(preds):
        raise ValueError(f'{seed}: missing required prediction columns')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical",action="store_true")
    p.add_argument('--config', default='configs/experiment.yaml')
    p.add_argument('--percent', type=int, default=1)
    p.add_argument('--seeds', nargs='+', type=int, default=None)
    p.add_argument('--repeats', type=int, default=1,
                   help='Independent random selections per seed; 1 for initial experiment, 3-5 for robustness')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    if args.repeats < 1:
        p.error('--repeats must be at least 1')

    config_file = require(Path(args.config))
    cfg = yaml.safe_load(config_file.read_text(encoding='utf-8'))
    if cfg['data']['representation'] != 'whole':
        raise ValueError('Expected whole-photograph representation')
    cfg['training']['workers'] = args.workers
    root = Path(cfg['paths']['work_dir'])
    base = root / 'results' / 'whole_dinov2_vitb14'
    if not base.is_dir():
        raise FileNotFoundError(f'Result directory missing: {base}')
    outbase = root / 'ablations' / 'random_classwise_q30'
    if not args.historical: outbase=outbase/cfg["experiments"]["run_tag"]
    manifest = require(root / 'manifests' / 'photographs.csv')
    manifest_table = pd.read_csv(manifest)
    if not {'image_id', 'class_label', 'split'}.issubset(manifest_table.columns):
        raise ValueError('Expected image_id/class_label/split in photographs.csv')
    truth = manifest_table.set_index('image_id', verify_integrity=True)
    if len(truth.index) != len(set(truth.index)):
        raise ValueError('Duplicate image_id in original manifest')

    planned = []
    print('Validation-only random class-wise Q30 ablation')
    print('Training-only ablation output:', outbase)
    print('DataLoader workers:', args.workers, '| repeats per seed:', args.repeats)

    if args.historical and not args.check_only: raise RuntimeError("Historical training is locked; use a new campaign")
    args.seeds=selected_seeds(cfg,args.seeds,args.historical)
    for seed in args.seeds:
        source=source_run(cfg,args.percent,seed,args.historical)
        ref_file = require(source / 'reference_vit' / 'best.pt')
        hp_file = require(source / 'hpo' / 'best_hp.json')
        pred_file = require(source / 'ensemble_teacher' / 'ensemble_unlabeled.csv')
        lab_file = require(source / 'labeled.csv')
        unl_file = require(source / 'unlabeled.csv')
        val_file = require(source / 'validation.csv')
        hp = json.loads(hp_file.read_text(encoding='utf-8'))
        preds = pd.read_csv(pred_file)
        labeled, unlabeled, val = (pd.read_csv(x) for x in (lab_file, unl_file, val_file))
        verify_input_tables(labeled, unlabeled, val, preds, seed)
        if not set(preds.sample_id).issubset(truth.index):
            raise ValueError(f'{seed}: pseudo-label images missing from manifest')
        known_truth = truth.loc[preds.sample_id]
        if not (known_truth['class_label'].to_numpy() == preds['class_label'].to_numpy()).all():
            raise ValueError(f'{seed}: pseudo-label source labels mismatch original manifest')
        if set(known_truth['split']) != {'train'}:
            raise ValueError(f'{seed}: pseudo-label examples include val/test images')

        top = top_q(preds, 0.30)
        expected = top.groupby('predicted_class').size().to_dict()
        for repeat in range(args.repeats):
            # Fixed and documented selection seed; distinct per seed/repeat.
            selection_seed = 300000 + args.percent * 10000 + seed * 100 + repeat
            random_selected = random_classwise_q(preds, 0.30, selection_seed)
            observed = random_selected.groupby('predicted_class').size().to_dict()
            if observed != expected:
                raise AssertionError(f'Random class counts differ from Top-Q counts: {observed} vs {expected}')
            pool = unlabeled.set_index('sample_id', drop=False)
            chosen = pool.loc[random_selected.sample_id.to_list()].reset_index(drop=True).copy()
            chosen['class_label'] = random_selected['predicted_class'].to_numpy()
            train = pd.concat([labeled, chosen], ignore_index=True)
            if train.sample_id.duplicated().any():
                raise ValueError(f'{seed}: duplicate IDs in adaptation train manifest')
            if set(train.source_group) & set(val.source_group):
                raise ValueError(f'{seed}: validation source overlap')

            folder = outbase / f'pct{args.percent:02d}_seed{seed}' / f'rep{repeat:02d}'
            identity = {
                'method': 'random_within_predicted_class_q30_v1',
                'percent': args.percent, 'seed': seed, 'repeat': repeat,
                'selection_seed': selection_seed, 'reference_checkpoint_sha256': file_sha256(ref_file),
                'hp_file_sha256': file_sha256(hp_file),
                'pseudo_predictions_sha256': file_sha256(pred_file),
                'labeled_file_sha256': file_sha256(lab_file),
                'unlabeled_file_sha256': file_sha256(unl_file),
                'validation_file_sha256': file_sha256(val_file),
                'config_used_for_training': cfg,
                'selected_sample_ids': random_selected.sample_id.tolist(),
                'selected_pseudo_labels': random_selected.predicted_class.tolist(),
                'adapted_training_seed': seed + 6000,
            }
            prior = folder / 'ablation_identity.json'
            if prior.exists() and json.loads(prior.read_text(encoding='utf-8')) != identity:
                raise RuntimeError(f'Existing ablation settings differ in {folder}. Use a new output folder.')
            row = dict(percent=args.percent, seed=seed, repeat=repeat,
                       selected=len(random_selected), labeled=len(labeled),
                       training_size=len(train),
                       random_q30_correctness=float((random_selected.predicted_class == random_selected.class_label).mean()),
                       ensemble_top_q30_correctness=float((top.predicted_class == top.class_label).mean()),
                       ablation_dir=str(folder))
            planned.append(row)
            print(f'Seed {seed} repeat {repeat}: labeled={len(labeled)}, selected={len(random_selected)}, '
                  f'random correctness={row["random_q30_correctness"]:.2%}, '
                  f'Top-Q correctness={row["ensemble_top_q30_correctness"]:.2%}', flush=True)
            if args.check_only:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            if not prior.exists():
                prior.write_text(json.dumps(identity, indent=2), encoding='utf-8')
            write_csv(random_selected, folder / 'selected_random_q30.csv')
            write_csv(train, folder / 'training_manifest.csv')
            backbone = extract_reference_backbone(ref_file)
            ckpt = fit_or_reuse(cfg, train, val, root, folder, seed + 6000, 'adapted', hp, backbone)
            val_preds = evaluate_or_reuse(cfg, ckpt, 'adapted', hp, val, root, folder / 'validation')
            val_metrics = metrics(val_preds, 'photo')
            row['val_accuracy_pct'] = 100 * val_metrics['accuracy']
            row['val_macro_f1'] = val_metrics['macro_f1']
            result = {'percent': args.percent, 'seed': seed, 'repeat': repeat,
                      'condition': 'random_predicted_class_q30', 'val': val_metrics}
            (folder / 'results_val.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            print(f'  Val accuracy: {row["val_accuracy_pct"]:.2f}% | '
                  f'macro-F1: {row["val_macro_f1"]:.4f}', flush=True)
    if args.check_only:
        print('\nCHECK ONLY PASSED; no training or output changes.')
    else:
        # Reconstruct from all completed repeats, so reruns/subsets won't erase prior rows.
        rows = []
        for f in sorted(outbase.glob('pct*_seed*/rep*/results_val.json')):
            d = json.loads(f.read_text(encoding='utf-8'))
            identity = json.loads((f.parent / 'ablation_identity.json').read_text(encoding='utf-8'))
            sel = pd.read_csv(f.parent / 'selected_random_q30.csv')
            preds = pd.read_csv(source_run(cfg,d['percent'],d['seed'],args.historical) / 'ensemble_teacher' / 'ensemble_unlabeled.csv')
            top = top_q(preds, 0.30)
            rows.append(dict(percent=d['percent'], seed=d['seed'], repeat=d['repeat'],
                             labeled=int(pd.read_csv(source_run(cfg,d['percent'],d['seed'],args.historical) / 'labeled.csv').shape[0]),
                             selected=len(sel),
                             random_q30_correctness=float((sel.predicted_class == sel.class_label).mean()),
                             ensemble_top_q30_correctness=float((top.predicted_class == top.class_label).mean()),
                             val_accuracy_pct=100*d['val']['accuracy'], val_macro_f1=d['val']['macro_f1'],
                             ablation_dir=str(f.parent)))
        summary = outbase / f'summary_all_val.csv'
        write_csv(pd.DataFrame(rows), summary)
        print('\nWrote summary:', summary)
        print(pd.DataFrame(rows).to_string(index=False))
        print('Reminder: only validation evaluation, no test set used.')


if __name__ == '__main__':
    main()

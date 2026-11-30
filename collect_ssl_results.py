"""Collect all four methods; never modify source results."""
import argparse,json
from pathlib import Path
import pandas as pd
import yaml

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/experiment.yaml');p.add_argument('--historical',action='store_true');p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--out',default=None);a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text());work=Path(cfg['paths']['work_dir']);tag=cfg['experiments']['run_tag'];rows=[];missing=[]
    from cept_vit.seeds import selected_seeds
    seeds=selected_seeds(cfg,historical=a.historical)
    for method in ('fixmatch','flexmatch','mean_teacher','freematch_style'):
        base=Path('ssl_baseline_results' if method in ('fixmatch','flexmatch') else 'ssl_additional_results') if a.historical else work/'ssl_results'/tag
        for pct in cfg['experiments']['percentages']:
            for seed in seeds:
                run=base/method/f'pct{pct:02d}_seed{seed}';m=run/f'metrics_{a.split}.json'
                if not m.exists() or not (run/f'complete_{a.split}.json').exists(): missing.append(dict(method=method,label_pct=pct,seed=seed));continue
                d=json.loads(m.read_text());rows.append(dict(method=method,label_pct=pct,seed=seed,**{k:d[k] for k in ('accuracy','macro_f1','balanced_accuracy')},**{f'f1_{c}':d['classification_report'][c]['f1-score'] for c in ('Background','Halophila','Posidonia','Amphibolis')}))
    out=Path(a.out or ('analysis_output/ssl_historical' if a.historical else f'analysis_output/{tag}/ssl'));out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(rows);df.to_csv(out/f'all_{a.split}.csv',index=False);pd.DataFrame(missing,columns=['method','label_pct','seed']).to_csv(out/f'missing_{a.split}.csv',index=False)
    if len(df):df.groupby(['method','label_pct']).agg({**{k:['mean','std'] for k in df.columns if k not in ('method','label_pct','seed')},'seed':'count'}).to_csv(out/f'aggregate_{a.split}.csv')
    print(f'{len(rows)} completed, {len(missing)} missing; {out}')
if __name__=='__main__':main()

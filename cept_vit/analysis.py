"""Generate basic publication tables and a label-budget plot from completed runs."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .engine import save_json,save_predictions
from .data import write_csv
from .runner import results_base

def analyze(cfg,final_test=False):
    split='test' if final_test else 'val'
    base=results_base(cfg)
    src=base/f'summary_{split}.csv'
    if not src.exists():raise FileNotFoundError(f'No result summary: {src}')
    df=pd.read_csv(src)
    if df.empty:raise ValueError('No rows in results table')
    numeric=[c for c in df.columns if c not in ('seed','label_pct')]
    agg=df.groupby('label_pct')[numeric].agg(['mean','std','count'])
    out=base/'analysis';out.mkdir(parents=True,exist_ok=True)
    agg.to_csv(out/f'grouped_results_{split}.csv')
    if 'q30_accuracy' in df and 'labeled_only_accuracy' in df:
        df['q30_minus_labeled_only_pp']=100*(df.q30_accuracy-df.labeled_only_accuracy)
        df['q30_minus_reference_pp']=100*(df.q30_accuracy-df.reference_accuracy)
        write_csv(df,out/f'paired_differences_{split}.csv')
    fig,ax=plt.subplots(figsize=(7.8,4.7))
    for key,label in [('reference_accuracy','Reference ViT'),('labeled_only_accuracy','Labeled-only Adapted ViT'),('q30_accuracy','Adapted ViT, top-30%')]:
        if key not in df:continue
        stat=df.groupby('label_pct')[key].agg(['mean','std'])
        ax.errorbar(stat.index,100*stat['mean'],yerr=100*stat['std'].fillna(0),marker='o',capsize=4,label=label)
    ax.set(xlabel='Labeled source photographs (%)',ylabel=f'{split.capitalize()} photograph accuracy (%)',title='CEPT-ViT DINOv2 label efficiency')
    ax.set_xticks(sorted(df.label_pct.unique()));ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(out/f'label_efficiency_{split}.png',dpi=180);plt.close(fig)
    print(f'Analysis saved to {out.resolve()}')

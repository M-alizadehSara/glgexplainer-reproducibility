"""Summarise the checkpoint audit and corrected runs, without retraining."""
import argparse,csv,statistics
from pathlib import Path
from .coverage_audit import DATASETS,csv_write
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--corrected');a=p.parse_args();root=Path(a.results)
    rows=[]
    for ds in DATASETS:
        rows.extend(csv.DictReader((root/f'{ds}_checkpoint_threshold.csv').open()))
    csv_write(root/'checkpoint_threshold_all.csv',rows)
    fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
    for ax,ds in zip(axes,DATASETS):
        rr=sorted([r for r in rows if r['dataset']==ds],key=lambda r:float(r['threshold_multiplier']));x=[float(r['threshold_multiplier']) for r in rr]
        for col,label in [('conditional_len_fidelity','Conditional fidelity'),('coverage','Coverage'),('coverage_adjusted_fidelity','Coverage-adjusted fidelity'),('purity','Concept purity')]:
            ax.plot(x,[100*float(r[col]) if r[col]!='' else float('nan') for r in rr],marker='o',ms=3,label=label)
        ax.set(title=ds,xlabel='Threshold multiplier',ylim=(0,105));ax.axvline(1,ls=':',color='grey');ax.grid(alpha=.2)
    axes[0].set_ylabel('Percent');handles,labels=axes[-1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False);fig.tight_layout(rect=[0,.13,1,1]);fig.savefig(root/'cross_dataset_threshold.png',dpi=180);fig.savefig(root/'cross_dataset_threshold.pdf');plt.close(fig)
    if a.corrected:
        c=Path(a.corrected);allrows=[]
        for f in sorted(c.glob('*/seed_*/metrics.csv')):allrows.extend(csv.DictReader(f.open()))
        csv_write(c/'all_metrics.csv',allrows);summary=[]
        for ds in DATASETS:
            rr=[r for r in allrows if r['dataset']==ds and r['split']=='TEST'];
            if not rr:continue
            out=dict(dataset=ds,n_seeds=len(rr),seeds=','.join(r['seed'] for r in rr))
            for col in ['conditional_len_fidelity','exact_rule_accuracy','purity','coverage_adjusted_fidelity','train_val_rule_fidelity','train_val_rule_accuracy']:
                vals=[float(r[col]) for r in rr if r[col]!=''];out[col+'_n']=len(vals);out[col+'_mean']=statistics.mean(vals) if vals else None;out[col+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
            summary.append(out)
        csv_write(c/'summary.csv',summary)
        if summary:print('Corrected summary:',summary)
    print('Checkpoint threshold summary:',root/'checkpoint_threshold_all.csv')
if __name__=='__main__':main()

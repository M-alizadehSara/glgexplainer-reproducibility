"""Summarize prespecified confirmation comparisons; never select on test."""
import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .design import CONFIRM_SEEDS,POLICIES

def summarise(out):
    lock=json.loads((out/'selection.json').read_text());w=lock['winner'];d=pd.read_csv(out/'confirmation_metrics.csv');d=d[d.split=='TEST'];assert not d.duplicated(['config','policy','seed']).any()
    expected={(c,p,s) for c in {'baseline',w['config']} for p in POLICIES for s in CONFIRM_SEEDS};assert set(zip(d.config,d.policy,d.seed))==expected
    fields=['conditional_len_fidelity','exact_rule_accuracy','purity','coverage_adjusted_fidelity','selected_epoch','epochs_run','training_seconds']
    agg=d.groupby(['config','policy'])[fields].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns];agg.reset_index().to_csv(out/'confirmation_summary.csv',index=False)
    def group(c,p):return d[(d.config==c)&(d.policy==p)].set_index('seed').sort_index()
    base=group('baseline','loss');winner=group(w['config'],w['policy']);delta=(winner[fields]-base[fields]);delta.to_csv(out/'paired_deltas.csv');stats=delta.agg(['mean','std']).T;stats['positive_seeds']=(delta>0).sum();stats.to_csv(out/'paired_summary.csv')
    # Additional descriptive within-trajectory checkpoint-policy comparisons.
    pairs=[]
    for c in sorted(d.config.unique()):
        change=group(c,'fidelity')[fields]-group(c,'loss')[fields]
        for s,r in change.iterrows():pairs.append(dict(config=c,seed=s,**r.to_dict()))
    pd.DataFrame(pairs).to_csv(out/'policy_deltas.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.6,3.8));
    for seed in CONFIRM_SEEDS:ax.plot([0,1],[100*base.loc[seed,'conditional_len_fidelity'],100*winner.loc[seed,'conditional_len_fidelity']],marker='o',alpha=.7,label=str(seed))
    ax.set_xticks([0,1],['Baseline / loss',f"{w['config']} / {w['policy']}"]);ax.set_ylabel('Test fidelity (%)');ax.set_ylim(0,103);ax.grid(axis='y',alpha=.2);ax.legend(title='Seed',ncol=5,loc='lower center',fontsize=8);fig.tight_layout();fig.savefig(out/'paired_fidelity.png',dpi=180);fig.savefig(out/'paired_fidelity.pdf');plt.close(fig)
    print(agg.to_string());print('Locked winner minus baseline:');print(stats.to_string());return agg,stats
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();summarise(a.out)

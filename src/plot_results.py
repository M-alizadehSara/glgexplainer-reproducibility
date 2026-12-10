"""Regenerate the two report figures and summarize completed training runs."""
import argparse,json,statistics,csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=Path('results/colab'));p.add_argument('--report',type=Path,default=Path('results/colab/figures'));a=p.parse_args();r=json.loads((a.results/'reproduction'/'metrics.json').read_text());a.report.mkdir(exist_ok=True,parents=True)
base=next(x for x in r if x['split']=='TEST' and x['scale']==1 and x['feature']==.1);x=sorted([base]+[x for x in r if x['experiment']=='threshold'],key=lambda z:z['scale'])
fig,ax=plt.subplots(figsize=(5.4,3.2))
for m,l in [('fidelity','Fidelity'),('purity','Concept purity'),('coverage','Coverage')]:ax.plot([v['scale'] for v in x],[v[m] for v in x],marker='o',label=l)
ax.set(xlabel='Threshold multiplier',ylabel='Metric (fraction)',ylim=(0,1.05),xticks=[.75,1,1.25,1.5]);ax.grid(alpha=.2);ax.legend(loc='lower left');fig.tight_layout();fig.savefig(a.report/'threshold.pdf');fig.savefig(a.results/'threshold.png',dpi=160);plt.close(fig)
x=sorted([x for x in r if x['split']=='TEST' and x['scale']==1],key=lambda z:z['feature']);fig,ax=plt.subplots(figsize=(5.4,3.2));pos=np.arange(3);width=.24
for i,(m,l) in enumerate([('fidelity','Fidelity'),('accuracy','Accuracy'),('purity','Purity')]):ax.bar(pos+(i-1)*width,[v[m] for v in x],width,label=l)
ax.set(xticks=pos,xticklabels=['0.0','0.1 (historical)','0.2'],ylim=(0,1.05),xlabel='Constant node feature',ylabel='Metric (fraction)');ax.legend(loc='upper left');fig.tight_layout();fig.savefig(a.report/'features.pdf');fig.savefig(a.results/'features.png',dpi=160);plt.close(fig)
summary=[]
for path in sorted(a.results.glob('*/metrics.json')):
    runs=[x for x in json.loads(path.read_text()) if x['experiment']=='retrain_portable' and x['split']=='TEST']
    for k in sorted({x['k'] for x in runs}):
        rows=[x for x in runs if x['k']==k];entry={'run':path.parent.name,'k':k,'n_seeds':len(rows),'seeds':','.join(str(x['seed']) for x in rows)}
        for metric in ['fidelity','accuracy','purity','seconds']:
            v=[x[metric] for x in rows];entry[metric+'_mean']=statistics.mean(v);entry[metric+'_sd']=statistics.stdev(v) if len(v)>1 else ''
        summary.append(entry)
if summary:
    with (a.results/'training_summary.csv').open('w') as f:w=csv.DictWriter(f,summary[0].keys());w.writeheader();w.writerows(summary)
    print(json.dumps(summary,indent=2))

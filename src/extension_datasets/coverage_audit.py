"""Audit supplied masks with the original readers, without PyG."""
import argparse, csv, json, types, contextlib, io
from pathlib import Path
import numpy as np
import networkx as nx
DATASETS={'BAMultiShapes':'GCN','Mutagenicity':'GCN_TF','HIN':'GCN'}
FACTORS=(0.5,0.75,0.9,1.,1.1,1.25,1.5)
SPLITS=('TRAIN','VAL','TEST')
def count_masks(root,ds,split):
    p=Path(root)/'local_explanations'/'PGExplainer'/ds/DATASETS[ds]/split
    files=[f for c in ('0','1') for f in (p/c).iterdir() if f.is_file() and not f.name.startswith('.')]
    ids=[f.stem.split('_')[-1] for f in files]
    if not files or len(set(ids))!=len(ids): raise ValueError(f'Empty or duplicate graph IDs: {p}')
    return len(files)
def normalized(seq):
    out=[]; k=-1
    for i,x in enumerate(seq):
        if i==0 or x!=seq[i-1]: k+=1
        out.append(k)
    return out
def reader_module(root,joint_labels=False):
    m=types.ModuleType('audit_reader'); source=(Path(root)/'code'/'local_explanations.py').read_text()
    assert source.count('import utils')==1
    nx.from_numpy_matrix=nx.from_numpy_array; nx.to_numpy_matrix=nx.to_numpy_array
    m.utils=types.SimpleNamespace(normalize_belonging=normalized)
    if joint_labels:
        assert source.count('ori_classes.append(gnn_pred)')==3
        source=source.replace('ori_classes.append(gnn_pred)','ori_classes.append((gnn_pred,int(c),pp))')
    exec(compile(source.replace('import utils',''),'local_explanations.py','exec'),m.__dict__)
    m.base=str(Path(root).resolve()/'local_explanations')+'/'
    return m
def read_scaled(le,ds,split,hp,factor=1.,true_reader=None):
    if factor<=0: raise ValueError('factor must be positive')
    original=le.elbow_method; le.elbow_method=lambda *a,**k: factor*original(*a,**k)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if ds=='BAMultiShapes':
                a,_,y,b,_,labels=(true_reader or le.read_bamultishapes)(split=split,evaluate_method=False,remove_mix=False,min_num_include=5); emb=None
            elif ds=='Mutagenicity':
                cut=hp['manual_cut']; a,_,_,y,b,_,labels,emb=(true_reader or le.read_mutagenicity)(split=split,evaluate_method=False,manual_cut=None if cut is None else cut*factor)
            else:
                a,_,_,y,b,_,labels,emb=(true_reader or le.read_hin)(split=split,priori_annotation=True)
        return a,y,b,labels,emb
    finally: le.elbow_method=original
def csv_write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',required=True);p.add_argument('--out',required=True);p.add_argument('--ann-results');a=p.parse_args()
    root=Path(a.upstream).resolve();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);le=reader_module(root);rows=[]
    for ds in DATASETS:
        hp=json.loads((root/'config'/f'{ds}_params.json').read_text())
        for s in SPLITS:
            total=count_masks(root,ds,s)
            for factor in (FACTORS if s=='TEST' else (1.,)):
                adj,y,b,lab,emb=read_scaled(le,ds,s,hp,factor);n=len(set(b));assert n==len(y) and len(adj)==len(b)==len(lab)
                rows.append(dict(dataset=ds,split=s,threshold_multiplier=factor,raw_masks=total,retained_graphs=n,components=len(adj),coverage=n/total));print(ds,s,factor,n,total,flush=True)
    csv_write(out/'mask_coverage.csv',rows)
    if a.ann_results:
        src=Path(a.ann_results);summaries=[]
        for ds in DATASETS:
            config=json.loads((src/ds/'config_used.json').read_text())
            for r in rows:
                if r['dataset']==ds and r['threshold_multiplier']==1:
                    assert r['retained_graphs']==config['data'][r['split']]['n_graphs'],r
                    assert r['components']==config['data'][r['split']]['n_explanations'],r
            for m in csv.DictReader((src/ds/'metrics.csv').open()):
                r=next(r for r in rows if r['dataset']==ds and r['split']==m['split'] and r['threshold_multiplier']==1)
                summaries.append(dict(dataset=ds,split=m['split'],experiment=m['experiment'],seed=m['seed'],raw_masks=r['raw_masks'],retained_graphs=r['retained_graphs'],coverage=r['coverage'],conditional_len_fidelity=float(m['len_fidelity']),estimated_caf=float(m['len_fidelity'])*r['coverage'],note='Derived from Ann reported fidelity and retained-mask coverage; exact evaluated IDs require rerun.'))
        csv_write(out/'ann_coverage_adjusted.csv',summaries)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for ds in DATASETS:
        r=[r for r in rows if r['dataset']==ds and r['split']=='TEST'];ax.plot([x['threshold_multiplier'] for x in r],[100*x['coverage'] for x in r],marker='o',label=ds)
    ax.set(xlabel='Original threshold multiplier',ylabel='Retained mask coverage (%)',ylim=(0,105));ax.axvline(1,ls=':',color='grey');ax.legend();fig.tight_layout();fig.savefig(out/'mask_coverage.png',dpi=180);fig.savefig(out/'mask_coverage.pdf');plt.close(fig)
if __name__=='__main__':main()

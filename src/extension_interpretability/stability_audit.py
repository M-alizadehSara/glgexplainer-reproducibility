"""E9-R: audit existing BAMultiShapes checkpoints, no retraining."""
import argparse, hashlib, itertools, json, pickle, platform, re
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from sympy import And, Or, Symbol, true, false, sympify
from src import experiment as ex
NAMES=['House','Grid','Wheel','No full motif','House + grid','House + wheel','Wheel + grid','All three']

def align(a,b,k):
    tab=np.zeros((k,k),dtype=int);np.add.at(tab,(a,b),1)
    r,c=linear_sum_assignment(-tab);mapping=np.empty(k,dtype=int);mapping[c]=r
    return mapping,float((mapping[b]==a).mean())

def truth_agreement(ma,mb,mapping):
    bits=torch.tensor(list(itertools.product([0,1],repeat=len(mapping))),dtype=torch.float32)
    with torch.no_grad():return float(((ma.logits(bits)>0)==(mb.logits(bits[:,mapping])>0)).all(1).double().mean())

def complexity(rule):
    r=sympify(rule);r=true if r is True else false if r is False else r;clauses=[] if r==false else list(r.args) if r.func==Or else [r]
    terms=[[] if c==true else list(c.args) if c.func==And else [c] for c in clauses]
    return dict(clauses=len(terms),literals=sum(map(len,terms)),multi_positive=sum(sum(isinstance(t,Symbol) for t in tms)>=2 for tms in terms))

def load_model(path,portable):
    s=torch.load(path,map_location='cpu',weights_only=True);m=ex.Model(len(s['prototypes' if portable else 'prototype_vectors']))
    if portable:m.load_state_dict(s)
    else:m.load_original(path)
    return m.eval()

def outputs(model,pack):
    with torch.no_grad():l,c,a,_=model(*pack)
    return a.numpy(),c.numpy().astype(int),(l>0).numpy()

def test_ids(root):
    rows=[];p=root/'local_explanations/PGExplainer/BAMultiShapes/GCN/TEST'
    for c in ['1','0']:
        for f in sorted((p/c).glob('*.pkl')):
            a=np.load(f,allow_pickle=True);g=nx.from_numpy_array((a>ex.elbow(a)).astype(np.int8));parts=[g.subgraph(cc) for cc in nx.connected_components(g) if len(cc)>2];parts=[h for h in parts if nx.diameter(h)!=h.number_of_edges()]
            if parts:rows.append((f,int(f.stem.split('_')[-1]),parts))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',type=Path,required=True);p.add_argument('--project',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.upstream;repo=a.project;out=a.out;out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    train=ex.read(root,'TRAIN');test=ex.read(root,'TEST');packs=[ex.pack(train),ex.pack(test)];print('Read',len(train['graphs']),len(test['graphs']),'components',flush=True)
    models=[('checkpoint',6,'supplied',root/'trained_models/BAMultiShapes.pt',False,(.98,.878584229390681))]
    for q in sorted((repo/'results/extension_refinement_corrected/BAMultiShapes').glob('seed_*/best.pt')):
        seed=int(q.parent.name.split('_')[-1]);m=pd.read_csv(q.parent/'metrics.csv').query("split=='TEST'").iloc[0];models.append(('corrected',6,seed,q,False,(m.conditional_len_fidelity,m.purity)))
    for q in sorted((repo/'results/extension_interpretability_refined/ablation_checkpoints').glob('*.pt')):
        k,seed=map(int,re.fullmatch(r'train_k(\d+)_seed(\d+)\.pt',q.name).groups());m=pd.read_csv(repo/'results/colab/ablation/metrics.csv').query("experiment=='retrain_portable' and split=='TEST' and k==@k and seed==@seed").iloc[0];models.append(('ablation',k,seed,q,True,(m.fidelity,m.purity)))
    assert len(models)==18, f'Expected 18 models; found {len(models)}'
    allrows=[];runs=[];conceptrows=[];rules=[];prov=[]
    for family,k,seed,path,portable,expected in models:
        model=load_model(path,portable);tr,te=[outputs(model,x) for x in packs];a_te,c,pred=te
        fidelity=float((pred==np.eye(2,dtype=bool)[test['y']]).all(1).mean());accuracy=float((pred==np.eye(2,dtype=bool)[test['gt']]).all(1).mean());occ=[]
        for j in range(k):
            counts=np.bincount(test['motifs'][a_te==j],minlength=8);n=counts.sum()
            if n:occ.append(counts.max()/n)
            conceptrows.append(dict(family=family,k=k,seed=seed,prototype=j,count=n,**dict(zip(NAMES,counts))))
        purity=float(np.mean(occ));form=ex.exact_formulas(model);r=dict(family=family,k=k,seed=seed,fidelity=fidelity,accuracy=accuracy,purity=purity,used=len(occ),observed_patterns=len(np.unique(c,axis=0)),invalid_outputs=float((pred.sum(1)!=1).mean()),saved_fidelity=expected[0],saved_purity=expected[1]);assert np.allclose([fidelity,purity],expected,atol=1e-5),(family,k,seed,r,expected)
        for cls,f in enumerate(form):
            co=complexity(f);r.update({f'class{cls}_{key}':v for key,v in co.items()});rules.append(dict(family=family,k=k,seed=seed,cls=cls,rule=f,**co))
        allrows.append(r);runs.append((family,k,seed,model,tr,te));prov.append(dict(family=family,k=k,seed=seed,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),file=path.name));print(family,k,seed,fidelity,purity,flush=True)
    pd.DataFrame(allrows).to_csv(out/'model_metrics.csv',index=False);pd.DataFrame(conceptrows).to_csv(out/'prototype_counts.csv',index=False);pd.DataFrame(rules).to_csv(out/'rules_complexity.csv',index=False)
    pairs=[]
    for A,B in itertools.combinations(runs,2):
        fa,ka,sa,ma,tr_a,te_a=A;fb,kb,sb,mb,tr_b,te_b=B
        if fa!=fb:continue
        r=dict(family=fa,k_a=ka,k_b=kb,seed_a=sa,seed_b=sb,test_component_ari=adjusted_rand_score(te_a[0],te_b[0]),test_graph_output_agreement=float((te_a[2]==te_b[2]).all(1).mean()))
        if ka==kb:
            mapping,train_match=align(tr_a[0],tr_b[0],ka);r.update(train_alignment_accuracy=train_match,test_aligned_assignment_accuracy=float((te_a[0]==mapping[te_b[0]]).mean()),aligned_truth_table_agreement=truth_agreement(ma,mb,mapping),mapping_b_to_a=json.dumps(mapping.tolist()))
        pairs.append(r)
    df=pd.DataFrame(pairs);df.to_csv(out/'pairwise_stability.csv',index=False);same=df[df.k_a==df.k_b];cols=['test_component_ari','test_graph_output_agreement','train_alignment_accuracy','test_aligned_assignment_accuracy','aligned_truth_table_agreement'];summary=same.groupby(['family','k_a'])[cols].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(out/'stability_summary.csv')
    A,X,Y=pickle.load((root/'datasets/BAMultiShapes/BAMultiShapes.pkl').open('rb'));ids=test_ids(root);assert len(ids)==100;assert all(int(f.parent.name)==Y[i] and np.all((np.load(f,allow_pickle=True)==0)|(np.asarray(A[i])!=0)) for f,i,_ in ids)
    cp=runs[0][-1];rows=[];fails=[]
    for j,(f,i,parts) in enumerate(ids):
        assert len(parts)==sum(test['group']==j) and int(f.parent.name)==test['gt'][j] and int(f.stem.split('_')[0])==test['y'][j]
        for h,idx in zip(parts,np.flatnonzero(test['group']==j)):assert np.array_equal(nx.to_numpy_array(h,dtype=np.float32),test['graphs'][idx])
        full=nx.from_numpy_array(np.asarray(A[i]));present=np.flatnonzero(cp[1][j]).tolist();fired=np.flatnonzero(cp[2][j]).tolist();r=dict(graph_id=i,mask=f.name,gt=int(Y[i]),gnn=int(test['y'][j]),fired=json.dumps(fired),present=json.dumps(present),full_detected_motifs=NAMES[ex.motif(full)],retained_detected_motifs='; '.join(NAMES[ex.motif(h)] for h in parts),retained_components=len(parts),faithful=fired==[int(test['y'][j])]);rows.append(r)
        if not r['faithful']:
            fails.append(r);fig,ax=plt.subplots(1,2,figsize=(7,3.2));pos=nx.spring_layout(full,seed=42);kept=nx.compose_all(parts);nx.draw_networkx(full,pos,ax=ax[0],node_size=45,with_labels=False);nx.draw_networkx_edges(full,pos,edgelist=list(kept.edges()),edge_color='tab:red',width=2,ax=ax[0]);nx.draw_networkx(kept,pos,ax=ax[1],node_size=65,with_labels=False);ax[0].set_title(f'Full graph {i} (retained edges red)');ax[1].set_title(f'Retained concepts {present}');fig.tight_layout();fig.savefig(out/f'failure_graph_{i}.png',dpi=180);plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'checkpoint_graph_audit.csv',index=False);pd.DataFrame(fails).to_csv(out/'failure_cases.csv',index=False);print(pd.DataFrame(fails).to_string(index=False),flush=True)
    m=runs[0][3];sweep=[]
    for v in range(75,151,5):
        d=ex.read(root,'TEST',v/100);r=ex.measure(m,d);sweep.append(dict(multiplier=v/100,retained=r['graphs'],coverage=r['coverage'],fidelity=r['fidelity'],purity=r['purity'],caf=r['coverage']*r['fidelity']));print('Threshold',v,flush=True)
    pd.DataFrame(sweep).to_csv(out/'fine_threshold.csv',index=False)
    original=pd.read_csv(repo/'results/extension_interpretability/cutoff_sweep.csv');assert np.allclose(original.iloc[:,1:].to_numpy(),[[r['retained'],r['coverage']*100,r['fidelity']*100] for r in sweep])
    fig,ax=plt.subplots(figsize=(7,4));s=pd.DataFrame(sweep)
    for key in ['coverage','fidelity','purity','caf']:ax.plot(s.multiplier,100*s[key],marker='.',label=key)
    ax.axvline(1,ls='--',color='gray');ax.set(xlabel='Threshold multiplier',ylabel='Percent',ylim=(0,105));ax.legend();fig.tight_layout();fig.savefig(out/'fine_threshold.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));g=same.groupby(['family','k_a'])[cols[:2]+[cols[-1]]].mean();g.plot.bar(ax=ax,rot=25);ax.set(ylabel='Mean pairwise score',ylim=(-.1,1.05),xlabel='Protocol / prototype count');fig.tight_layout();fig.savefig(out/'stability.png',dpi=180);plt.close(fig)
    (out/'provenance.json').write_text(json.dumps(dict(models=prov,python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,networkx=nx.__version__,alignment='Hungarian on TRAIN components only; ARI permutation invariant; truth-table agreement includes unobserved patterns; descriptive pairs not independent samples.'),indent=2));print(summary.to_string(),flush=True)
if __name__=='__main__':main()

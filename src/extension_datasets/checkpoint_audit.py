"""Fixed-checkpoint sensitivity and concept audit without PyG.
Uses original mask readers and explicit PyTorch implementations of checkpoint operations.
Rules are derived from the entire Boolean concept truth table, never from test labels.
"""
import argparse, itertools, json, platform, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import networkx as nx
from sympy import SOPform, symbols
from .coverage_audit import DATASETS, FACTORS, count_masks, reader_module, read_scaled, csv_write

ATOM=('C','O','Cl','H','N','F','Br','S','P','I','Na','K','Li','Ca')
ROLE=('M','P','A','N','EGO')
NAMES={'BAMultiShapes':['house','grid','wheel','ba','house+grid','house+wheel','wheel+grid','all'], 'Mutagenicity':['NO2','Other'], 'HIN':['M','N','NA','PAT','NP','MN','MP','OTHERS']}

def logits(state, c):
    z=torch.einsum('nk,chk->nch',c,state['len_model.0.weight'])+state['len_model.0.bias'].transpose(0,1)
    for j in (2,4): z=F.linear(F.leaky_relu(z),state[f'len_model.{j}.weight'],state[f'len_model.{j}.bias'])
    return z.squeeze(-1)

def gat(x,src,dst,s,p):
    # PyG GATv2Conv: source and target projections, add one self-loop per node,
    # attention normalized over incoming edges, concatenate heads.
    n=len(x); h=s[p+'att'].shape[1]; k=s[p+'att'].shape[2]
    a=F.linear(x,s[p+'lin_l.weight'],s[p+'lin_l.bias']).reshape(n,h,k)
    b=F.linear(x,s[p+'lin_r.weight'],s[p+'lin_r.bias']).reshape(n,h,k)
    keep=src!=dst; loop=torch.arange(n);src=torch.cat([src[keep],loop]);dst=torch.cat([dst[keep],loop])
    score=(F.leaky_relu(a[src]+b[dst],negative_slope=.2)*s[p+'att']).sum(-1)
    idx=dst[:,None].expand_as(score); maximum=torch.full((n,h),-torch.inf).scatter_reduce_(0,idx,score,reduce='amax',include_self=True)
    exp=(score-maximum[dst]).exp();den=torch.zeros(n,h).index_add_(0,dst,exp)
    weights=exp/den[dst]; out=torch.zeros(n,h,k).index_add_(0,dst,a[src]*weights[...,None])
    return out.reshape(n,h*k)+s[p+'bias']

def embed(state,ds,adj,features):
    # Batch disconnected components as a single graph, pool using component IDs.
    sizes=np.array([len(a) for a in adj]); group=torch.repeat_interleave(torch.arange(len(sizes)),torch.tensor(sizes)); n=int(sizes.sum()); offsets=np.r_[0,sizes.cumsum()[:-1]]
    edges=[np.stack(np.nonzero(a))+offset for a,offset in zip(adj,offsets)]
    src,dst=torch.from_numpy(np.concatenate(edges,axis=1)).long()
    x=torch.full((n,5),.1) if ds=='BAMultiShapes' else torch.tensor(np.concatenate(features),dtype=torch.float32)
    for j in range(5 if ds=='HIN' else 2):
        p=f'le_model.convs.{j}.'
        if ds=='HIN': x=F.leaky_relu(gat(x,src,dst,state,p))
        else:
            neighbors=torch.zeros_like(x).index_add_(0,dst,x[src]); x=F.leaky_relu(F.leaky_relu(F.linear(neighbors+(1+state[p+'eps'])*x,state[p+'nn.0.weight'],state[p+'nn.0.bias'])))
    sums=torch.zeros(len(sizes),x.shape[1]).index_add_(0,group,x)
    maximum=torch.full_like(sums,-torch.inf).scatter_reduce_(0,group[:,None].expand_as(x),x,reduce='amax',include_self=True)
    pooled=torch.cat([sums/torch.tensor(sizes)[:,None],sums,maximum],dim=1)
    return F.leaky_relu(F.linear(pooled,state['le_model.proj.weight'],state['le_model.proj.bias']))

def frozen_rules(state):
    k=len(state['prototype_vectors']); bits=list(itertools.product((0,1),repeat=k)); truth=logits(state,torch.tensor(bits,dtype=torch.float32))>0
    syms=symbols(f'p0:{k}');rules=[SOPform(syms,[list(b) for b,v in zip(bits,truth[:,i]) if v]) for i in range(2)]
    lookup={tuple(b):tuple(bool(r.subs(dict(zip(syms,map(bool,b))))) for r in rules) for b in bits}
    assert all(lookup[b]==tuple(map(bool,v)) for b,v in zip(bits,truth.tolist()))
    return [str(r) for r in rules],lookup

@torch.no_grad()
def evaluate(state,ds,adj,y,bel,labels,emb,total):
    rules,lookup=frozen_rules(state); n=len(y)
    if not n:
        return dict(raw_masks=total,retained_graphs=0,evaluated_graphs=0,coverage=0.,conditional_len_fidelity=None,conditional_formula_fidelity=None,accuracy=None,purity=None,coverage_adjusted_fidelity=0.,components=0,formulas=' || '.join(rules)),None
    # Use bounded component batches for memory; deterministic evaluation.
    e=torch.cat([embed(state,ds,adj[i:i+64],None if emb is None else emb[i:i+64]) for i in range(0,len(adj),64)])
    d=torch.cdist(e,state['prototype_vectors']); assign=d.argmin(1);k=d.shape[1]; c=torch.zeros(n,k);c[torch.tensor(bel),assign]=1
    # Labels are (GNN prediction, true label, file name); order is original-reader order.
    f=torch.tensor([v[0] for v in y]); truth=torch.tensor([v[1] for v in y]);pred=logits(state,c)>0
    formula=torch.tensor([lookup[tuple(map(int,b))] for b in c.tolist()]);assert torch.equal(formula,pred)
    correct=(pred==F.one_hot(f,2).bool()).all(1);acc=(formula==F.one_hot(truth,2).bool()).all(1)
    clusters=[]; lab=np.array(labels);a=assign.numpy()
    for p in range(k):
        counts=np.bincount(lab[a==p],minlength=len(NAMES[ds]));clusters.append(dict(prototype=p,count=int(counts.sum()),purity=float(counts.max()/counts.sum()) if counts.sum() else None,**{name:int(v) for name,v in zip(NAMES[ds],counts)}))
    pur=[r['purity'] for r in clusters if r['count']]
    result=dict(raw_masks=total,retained_graphs=n,evaluated_graphs=n,coverage=n/total,conditional_len_fidelity=float(correct.double().mean()),conditional_formula_fidelity=float(correct.double().mean()),accuracy=float(acc.double().mean()),purity=float(np.mean(pur)),coverage_adjusted_fidelity=int(correct.sum())/total,components=len(adj),formulas=' || '.join(rules))
    return result,dict(clusters=clusters,assign=a,dist=d.numpy(),labels=lab,concepts=c.numpy(),correct=correct.numpy())

def plots(ds,adj,y,bel,emb,details,out):
    import matplotlib.pyplot as plt
    rows=details['clusters'];csv_write(out/f'{ds}_checkpoint_clusters.csv',rows)
    names=NAMES[ds];table=np.array([[r[n] for n in names] for r in rows]);fig,ax=plt.subplots(figsize=(max(6,len(names)),3.8));im=ax.imshow(table,aspect='auto',cmap='Blues');ax.set(xticks=range(len(names)),xticklabels=names,yticks=range(len(rows)),yticklabels=[f'p{i}' for i in range(len(rows))],xlabel='Original annotation',ylabel='Prototype');plt.setp(ax.get_xticklabels(),rotation=35,ha='right');
    for i,j in itertools.product(range(len(rows)),range(len(names))): ax.text(j,i,str(table[i,j]),ha='center',va='center',color='white' if table[i,j]>table.max()/2 else 'black')
    fig.colorbar(im,ax=ax,label='Components');fig.tight_layout();fig.savefig(out/f'{ds}_checkpoint_clusters.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,len(rows),figsize=(3.5*len(rows),3.4),squeeze=False); reps=[]
    for i,ax in enumerate(axes[0]):
        ids=np.flatnonzero(details['assign']==i);ax.axis('off')
        if not len(ids):ax.set_title(f'p{i}: unused');continue
        q=int(ids[np.argmin(details['dist'][ids,i])]);g=nx.from_numpy_array(adj[q]); attrs=None
        if emb is not None: attrs=[(ATOM if ds=='Mutagenicity' else ROLE)[v] for v in np.argmax(emb[q],axis=1)]
        nx.draw_networkx(g,pos=nx.spring_layout(g,seed=42),ax=ax,node_size=240,font_size=7,labels=None if attrs is None else dict(enumerate(attrs)),with_labels=attrs is not None,node_color='lightblue')
        ax.set_title(f'p{i} · {NAMES[ds][details["labels"][q]]}\nn={len(ids)}, purity={rows[i]["purity"]:.2f}',fontsize=10)
        reps.append(dict(prototype=i,component_index=q,source_mask=y[bel[q]][2],annotation=NAMES[ds][details['labels'][q]],distance=float(details['dist'][q,i])))
    fig.tight_layout();fig.savefig(out/f'{ds}_checkpoint_representatives.png',dpi=180);plt.close(fig);csv_write(out/f'{ds}_checkpoint_representatives.csv',reps)

def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',required=True);p.add_argument('--out',required=True);p.add_argument('--datasets',nargs='+',default=list(DATASETS));p.add_argument('--factors',nargs='+',type=float,default=FACTORS);a=p.parse_args();root=Path(a.upstream).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);start=time.perf_counter()
    le=reader_module(root,joint_labels=True)
    for ds in a.datasets:
        rows=[];hp=json.loads((root/'config'/f'{ds}_params.json').read_text());s=torch.load(root/'trained_models'/f'{ds}.pt',map_location='cpu',weights_only=True)
        for f in a.factors:
            adj,y,bel,labels,emb=read_scaled(le,ds,'TEST',hp,f);result,details=evaluate(s,ds,adj,y,bel,labels,emb,count_masks(root,ds,'TEST'));row=dict(dataset=ds,split='TEST',threshold_multiplier=f,**result);rows.append(row);csv_write(out/f'{ds}_checkpoint_threshold.csv',rows);print(ds,f,result,flush=True)
            if f==1 and details:plots(ds,adj,y,bel,emb,details,out)
    (out/'checkpoint_environment.json').write_text(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,networkx=nx.__version__,seconds=time.perf_counter()-start,threads=2,protocol='Portable checkpoint audit; Boolean truth-table rules; no test labels used to derive rules.'),indent=2))
if __name__=='__main__':main()

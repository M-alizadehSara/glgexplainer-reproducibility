"""Portable checkpoint study of GLGExplainer on BAMultiShapes (Azzolin et al., ICLR 2023)."""
import argparse, csv, itertools, json, platform, time, resource
from pathlib import Path
import numpy as np
import networkx as nx
import torch
from torch import nn
from torch.nn import functional as F
from sympy import symbols, SOPform

PATTERNS=[nx.house_graph(), nx.grid_2d_graph(3,3), nx.wheel_graph(6)]
def motif(g):
    ids=tuple(i for i,p in enumerate(PATTERNS) if nx.algorithms.isomorphism.GraphMatcher(g,p).subgraph_is_isomorphic())
    return {():3,(0,):0,(1,):1,(2,):2,(0,1):4,(0,2):5,(1,2):6,(0,1,2):7}[ids]
def elbow(a):
    w=np.convolve(sorted(np.triu(a).flatten(),reverse=True),np.ones(5),'valid')/5
    for i in range(5,len(w)-2):
        d=w[i-1]-w[i]
        if d>0 and d>=.4*(w[0]-w[i-2])+(w[0]-w[i-2]): return w[i]
    return w.mean()
def read(repo,split,scale=1.):
    path=repo/'local_explanations/PGExplainer/BAMultiShapes/GCN'/split
    graphs=[]; ys=[]; gt=[]; group=[]; motifs=[]; total=0
    for c in ['1','0']:
        for p in sorted((path/c).glob('*.pkl')):
            total+=1; a=np.load(p,allow_pickle=True)
            g=nx.from_numpy_array((a>elbow(a)*scale).astype(np.int8))
            local=[g.subgraph(cc) for cc in nx.connected_components(g) if len(cc)>2]
            local=[h for h in local if nx.diameter(h)!=h.number_of_edges()]
            if not local: continue
            for h in local:
                graphs.append(nx.to_numpy_array(h,dtype=np.float32)); group.append(len(ys)); motifs.append(motif(h))
            ys.append(int(p.stem.split('_')[0])); gt.append(int(c))
    assert graphs, f'No explanations found: {path}'
    return dict(graphs=graphs,group=np.array(group),motifs=np.array(motifs),y=np.array(ys),gt=np.array(gt),total=total)
class Model(nn.Module):
    def __init__(self,k=6):
        super().__init__(); self.prototypes=nn.Parameter(torch.rand(k,10)); self.gin=nn.ModuleList([nn.Linear(5,20),nn.Linear(20,20)]); self.proj=nn.Linear(60,10)
        self.w=nn.Parameter(torch.empty(2,10,k)); self.b=nn.Parameter(torch.empty(2,1,10)); nn.init.kaiming_uniform_(self.w,a=5**.5); nn.init.uniform_(self.b,-1/(10*k)**.5,1/(10*k)**.5)
        self.lin2=nn.Linear(10,5); self.lin4=nn.Linear(5,1); self.feature_value=.1
    def load_original(self,path):
        s=torch.load(path,map_location='cpu',weights_only=True); mapping={'prototypes':'prototype_vectors','w':'len_model.0.weight','b':'len_model.0.bias'}
        for i in range(2):
            for key in ['weight','bias']: mapping[f'gin.{i}.{key}']=f'le_model.convs.{i}.nn.0.{key}'
            assert torch.all(s[f'le_model.convs.{i}.eps']==0)
        for new,old in [('proj','le_model.proj'),('lin2','len_model.2'),('lin4','len_model.4')]:
            for key in ['weight','bias']: mapping[f'{new}.{key}']=f'{old}.{key}'
        self.load_state_dict({k:s[v] for k,v in mapping.items()})
    def embed(self,a,mask):
        x=torch.full((*mask.shape,5),self.feature_value)*mask[...,None]
        for layer in self.gin:
            x=F.leaky_relu(F.dropout(F.leaky_relu(layer(a@x+x)),p=.1,training=self.training))*mask[...,None]
        sums=x.sum(1); mean=sums/mask.sum(1,keepdim=True); maximum=x.masked_fill(~mask[...,None],-torch.inf).amax(1)
        return F.leaky_relu(self.proj(torch.cat([mean,sums,maximum],1)))
    def logits(self,c):
        z=torch.einsum('nk,chk->nch',c,self.w)+self.b.transpose(0,1)
        return self.lin4(F.leaky_relu(self.lin2(F.leaky_relu(z)))).squeeze(-1)
    def forward(self,a,mask,group,n):
        e=self.embed(a,mask); d=torch.cdist(e,self.prototypes).square(); soft=F.softmax(torch.log((d+1)/(d+1e-6)),dim=-1); hard=F.one_hot(soft.argmax(1),self.prototypes.shape[0]).float(); assign=hard-soft.detach()+soft
        c=torch.zeros(n,assign.shape[1]).scatter_reduce(0,group[:,None].expand_as(assign),assign,reduce='amax',include_self=False)
        return self.logits(c),c,hard.argmax(1),d

def pack(data,indices=None):
    if indices is None: indices=np.arange(len(data['y']))
    selected=np.isin(data['group'],indices); graphs=[g for g,keep in zip(data['graphs'],selected) if keep]; n=max(len(g) for g in graphs)
    a=torch.zeros(len(graphs),n,n); mask=torch.zeros(len(graphs),n,dtype=torch.bool)
    for i,g in enumerate(graphs): a[i,:len(g),:len(g)]=torch.from_numpy(g); mask[i,:len(g)]=True
    lookup=np.full(len(data['y']),-1); lookup[indices]=np.arange(len(indices)); group=torch.tensor(lookup[data['group'][selected]])
    return a,mask,group,len(indices)
def exact_formulas(model):
    k=len(model.prototypes); combos=list(itertools.product([0,1],repeat=k)); y=model.logits(torch.tensor(combos,dtype=torch.float32))>0
    return [str(SOPform(symbols(f'p0:{k}'),[list(bits) for bits,positive in zip(combos,y[:,i]) if positive])) for i in range(2)]
def measure(model,data):
    model.eval()
    with torch.no_grad():
        logits,c,assign,_=model(*pack(data)); pred=logits.argmax(1).numpy(); strict=(logits>0).numpy(); y=data['y']; gt=data['gt']; truth=np.eye(2,dtype=bool)[y]; actual=np.eye(2,dtype=bool)[gt]; purity=[]; counts=[]
        for i in range(len(model.prototypes)):
            lab=data['motifs'][assign.numpy()==i]; counts.append(int(len(lab)))
            if len(lab): purity.append(float(np.bincount(lab).max()/len(lab)))
        return dict(graphs=len(y),total=data['total'],coverage=len(y)/data['total'],components=len(assign),fidelity=float(np.mean(np.all(strict==truth,axis=1))),argmax_fidelity=float(np.mean(pred==y)),accuracy=float(np.mean(np.all(strict==actual,axis=1))),gnn_accuracy=float(np.mean(y==gt)),purity=float(np.mean(purity)),purity_sd=float(np.std(purity)),counts=counts,patterns=int(len(torch.unique(c,dim=0))),formulas=exact_formulas(model))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--repo',type=Path,required=True); p.add_argument('--out',type=Path,default=Path('results')); p.add_argument('--threads',type=int,default=2); p.add_argument('--train',action='store_true'); p.add_argument('--epochs',type=int,default=2000); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46]); p.add_argument('--prototypes',type=int,nargs='+',default=[6]); args=p.parse_args(); torch.set_num_threads(args.threads); args.out.mkdir(parents=True,exist_ok=True); rows=[]; start=time.perf_counter(); model=Model(); model.load_original(args.repo/'trained_models/BAMultiShapes.pt'); sets={}
    for split in ['TRAIN','VAL','TEST']:
        t=time.perf_counter(); data=read(args.repo,split); sets[split]=data
        for feature in [.1,.2,0.]:
            model.feature_value=feature; result=measure(model,data); rows.append(dict(experiment='checkpoint',split=split,scale=1.,feature=feature,seed=None,k=6,seconds=time.perf_counter()-t,**result)); print(rows[-1],flush=True)
    model.feature_value=.1
    for scale in [.75,1.25,1.5]:
        t=time.perf_counter(); data=read(args.repo,'TEST',scale); rows.append(dict(experiment='threshold',split='TEST',scale=scale,feature=.1,seed=None,k=6,seconds=time.perf_counter()-t,**measure(model,data))); print(rows[-1],flush=True)
    if args.train:
        for k in args.prototypes:
            for seed in args.seeds:
                t=time.perf_counter(); torch.manual_seed(seed); rng=np.random.default_rng(seed); m=Model(k); opt=torch.optim.Adam([{'params':list(m.gin.parameters())+list(m.proj.parameters()),'lr':.001},{'params':[m.prototypes],'lr':.001},{'params':[m.w,m.b]+list(m.lin2.parameters())+list(m.lin4.parameters()),'lr':.0005}]); best=-1.; best_epoch=0; train=sets['TRAIN']; val=sets['VAL']; valpack=pack(val); vy=F.one_hot(torch.tensor(val['y']),2).float()
                for epoch in range(1,args.epochs+1):
                    m.train(); order=rng.permutation(len(train['y']))
                    for indices in np.array_split(order,max(1,int(np.ceil(len(order)/128)))):
                        opt.zero_grad(); pred,_,_,d=m(*pack(train,indices)); y=F.one_hot(torch.tensor(train['y'][indices]),2).float(); prob=pred.sigmoid(); pt=prob*y+(1-prob)*(1-y); loss=.5*(F.binary_cross_entropy_with_logits(pred,y,reduction='none')*(1-pt).square()).mean()+.09*d.min(0).values.mean()+.00099*d.min(1).values.mean(); loss.backward(); opt.step()
                    m.eval()
                    with torch.no_grad(): score=float(((m(*valpack)[0]>0)==vy.bool()).all(1).float().mean())
                    if score>best: best=score; best_epoch=epoch; best_state={key:v.detach().clone() for key,v in m.state_dict().items()}
                    if epoch-best_epoch>100: break
                m.load_state_dict(best_state); torch.save(best_state,args.out/f'train_k{k}_seed{seed}.pt')
                for split,data in sets.items():
                    rows.append(dict(experiment='retrain_portable',split=split,scale=1.,feature=.1,seed=seed,k=k,seconds=time.perf_counter()-t,epochs=epoch,best_epoch=best_epoch,**measure(m,data))); print(rows[-1],flush=True)
    (args.out/'metrics.json').write_text(json.dumps(rows,indent=2)); keys=sorted(set().union(*(r.keys() for r in rows)))
    with (args.out/'metrics.csv').open('w') as f: w=csv.DictWriter(f,keys); w.writeheader(); w.writerows(rows)
    (args.out/'environment.json').write_text(json.dumps(dict(platform=platform.platform(),python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,networkx=nx.__version__,threads=args.threads,elapsed_seconds=time.perf_counter()-start,peak_rss_raw=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_rss_unit='bytes on macOS; KiB on Linux'),indent=2))
if __name__=='__main__': main()

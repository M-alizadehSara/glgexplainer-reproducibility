"""Separate corrected training protocol (E6-R) using the original-code adapter.
Writes to its own output directory; E6 results are left unchanged. All seed-dependent model components initialized after loaders;
all graph groups retained; lowest validation-loss state restored on every stop;
fixed rules derived on train/validation OR exact Boolean model truth table.
"""
import argparse, contextlib, copy, csv, importlib.metadata, io, json, os, platform, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from . import glg
from .coverage_audit import DATASETS, count_masks, csv_write
from .checkpoint_audit import frozen_rules, NAMES, plots

class CompleteGroupedSampler:
    def __init__(self, belonging, size, seed, shuffle):
        self.groups=[np.flatnonzero(np.asarray(belonging)==i).tolist() for i in sorted(set(belonging))]
        self.size=size;self.rng=random.Random(seed);self.shuffle=shuffle
    def __iter__(self):
        ids=list(range(len(self.groups)))
        if self.shuffle:self.rng.shuffle(ids)
        for start in range(0,len(ids),self.size):
            yield [j for i in ids[start:start+self.size] for j in self.groups[i]]
    def __len__(self):return (len(self.groups)+self.size-1)//self.size

def make_explainer(ds,hp,splits,seed):
    from torch_geometric.loader import DataLoader
    models=glg._M['models']
    L={s:DataLoader(d['ds'],batch_sampler=CompleteGroupedSampler(d['bel'],128 if s=='TRAIN' else 256,seed,s=='TRAIN')) for s,d in splits.items()}
    # Seed AFTER constructing loaders; all model parameters and training order vary by seed.
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    lm=models.LEN(hp['num_prototypes'],hp['LEN_temperature'],remove_attention=hp['remove_attention'])
    kw=dict(num_features=hp['num_le_features'],activation=hp['activation'],num_hidden=hp['dim_prototypes'])
    if ds=='HIN':kw.update(backbone=hp['embedder_backbone'],num_layers=hp['embedder_num_layers'])
    em=models.LEEmbedder(**kw)
    ex=models.GLGExplainer(lm,em,'cpu',hyper_params=hp,classes_names=glg.CLASS_NAMES(ds),dataset_name=ds,num_classes=2)
    return ex,L

def fit(ex,L,hp,out):
    # Preserve the upstream loss, optimizer, temperature schedule, epoch range and patience.
    # Do not call its periodic formula inspection or its inconsistent checkpoint restoration.
    best=None;best_loss=float('inf');best_epoch=0;history=[]
    for epoch in range(1,hp['num_epochs']):
        tr=ex.train_epoch(L['TRAIN']);va=ex.train_epoch(L['VAL'],train=False)
        vl=float(va['loss']);tl=float(tr['loss'])
        if not np.isfinite(vl) or not np.isfinite(tl):raise RuntimeError(f'Nonfinite loss at epoch {epoch}')
        history.append(dict(epoch=epoch,train_loss=tl,val_loss=vl,train_fidelity=float(tr['acc_overall']),val_fidelity=float(va['acc_overall']),train_purity=float(tr['cluster_acc_mean']),val_purity=float(va['cluster_acc_mean'])))
        ex.temp-=(hp['ts']-hp['te'])/hp['num_epochs']
        if vl<best_loss:
            best_loss=vl;best_epoch=epoch;best={k:v.detach().clone().cpu() for k,v in ex.state_dict().items()}
        if epoch%50==0:print(f'epoch {epoch}: val_loss={vl:.5f}, best={best_epoch}',flush=True);csv_write(out/'history.csv',history)
        if ex.early_stopping.on_epoch_end(epoch,vl):break
    if best is None:raise RuntimeError('No valid checkpoint')
    ex.load_state_dict(best);torch.save(best,out/'best.pt');csv_write(out/'history.csv',history)
    return dict(epochs_run=epoch,best_epoch=best_epoch,best_val_loss=best_loss,stop_reason='early_stopping' if ex.early_stopping.stop_training else 'epoch_limit')

@torch.no_grad()
def collect(ex,d):
    """Independent evaluation: process all components, check all graph IDs; no dropped final group."""
    from torch_geometric.loader import DataLoader
    ex.eval(); u=glg._M['utils']; n=d['n_graphs'];k=len(ex.prototype_vectors)
    e=[];labels=[];ids=[];groups=[];preds=[]
    for b in DataLoader(d['ds'],batch_size=128,shuffle=False):
        e.append(ex.le_model(b.x,b.edge_index,b.batch));labels.append(b.y);ids.append(b.le_id);groups.append(b.graph_id);preds.append(b.task_y)
    e=torch.cat(e);labels=torch.cat(labels).long();ids=torch.cat(ids).long();groups=torch.cat(groups).long();preds=torch.cat(preds).long()
    assert torch.equal(ids,torch.arange(len(d['ds']))) and set(groups.tolist())==set(range(n))
    assign=u.prototype_assignement(ex.hyper['assign_func'],e,ex.prototype_vectors,temp=1).argmax(1)
    x=torch.zeros(n,k);x[groups,assign]=1
    y=torch.zeros(n,dtype=torch.long);y[groups]=preds
    true=torch.zeros(n,dtype=torch.long)
    for j,g in enumerate(d['bel']):true[g]=int(d['ds_true'][j].task_y)
    return dict(x=x,y=F.one_hot(y,2).float(),true=F.one_hot(true,2).float(),labels=labels.numpy(),assign=assign.numpy(),dist=torch.cdist(e,ex.prototype_vectors).numpy())

@torch.no_grad()
def train_val_formulas(ex,tr,va):
    x=torch.cat([tr['x'],va['x']]);y=torch.cat([tr['y'],va['y']]);n=len(tr['x'])
    entropy=glg._M['entropy'];ex.len_model(x)
    return [entropy.explain_class(ex.len_model,x,y,train_mask=torch.arange(n),val_mask=torch.arange(n,len(x)),target_class=c,max_accuracy=True,topk_explanations=3000,try_all=False)[0] for c in range(2)]

@torch.no_grad()
def evaluate(ex,d,ds,split,total,rules,exact_lookup):
    x=d['x'];y=d['y'];pred=ex.len_model(x).squeeze(-1)>0;correct=(pred==y.bool()).all(1)
    formula=torch.tensor([exact_lookup[tuple(map(int,b))] for b in x.tolist()]);assert torch.equal(pred,formula)
    exact_acc=(formula==d['true'].bool()).all(1)
    pur=[];clusters=[]
    for p in range(len(ex.prototype_vectors)):
        counts=np.bincount(d['labels'][d['assign']==p],minlength=len(NAMES[ds]));n=int(counts.sum());q=float(counts.max()/n) if n else None
        if n:pur.append(q)
        clusters.append(dict(prototype=p,count=n,purity=q,**{name:int(v) for name,v in zip(NAMES[ds],counts)}))
    m= torch.arange(len(x)); test=glg._M['test_explanations'];rf=ra=None
    if rules is not None:
        rf=float(test(rules,x,y,mask=m,material=False)[0]);ra=float(test(rules,x,d['true'],mask=m,material=False)[0])
    result=dict(dataset=ds,split=split,raw_masks=total,evaluated_graphs=len(x),coverage=len(x)/total,conditional_len_fidelity=float(correct.double().mean()),coverage_adjusted_fidelity=int(correct.sum())/total,exact_rule_accuracy=float(exact_acc.double().mean()),train_val_rule_fidelity=rf,train_val_rule_accuracy=ra,purity=float(np.mean(pur)),concepts_used=len(pur))
    return result,clusters

def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',required=True);p.add_argument('--out',required=True);p.add_argument('--datasets',nargs='+',default=list(DATASETS));p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46]);p.add_argument('--threads',type=int,default=2);p.add_argument('--num-prototypes',type=int,default=None,help='E10: override num_prototypes (K); results go to <out>/<dataset>_K<K>');p.add_argument('--max-epochs',type=int,default=None,help='Only for smoke tests');a=p.parse_args();root=Path(a.upstream).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(a.threads)
    # Separate output directory; existing E6 results are not modified.
    glg.setup(root);env=dict(python=platform.python_version(),torch=torch.__version__,platform=platform.platform(),threads=a.threads,versions={p:importlib.metadata.version(p) for p in ['torch-geometric','torch-explain','numpy','networkx','scikit-learn','sympy']},protocol='Corrected grouped batches, seed order, explicit best-loss restore, no periodic formula inspection. Separate from E6.');(out/'environment.json').write_text(json.dumps(env,indent=2))
    for ds in a.datasets:
        hp=glg.load_config(ds);splits=glg.load_splits(ds,hp);tag=ds
        if a.num_prototypes is not None:hp['num_prototypes']=a.num_prototypes;tag=f'{ds}_K{a.num_prototypes}'
        if a.max_epochs is not None:hp['num_epochs']=a.max_epochs
        (out/tag).mkdir(exist_ok=True);(out/tag/'config.json').write_text(json.dumps(hp,indent=2))
        for seed in a.seeds:
            run=out/tag/f'seed_{seed}';run.mkdir(exist_ok=True);start=time.perf_counter();print(f'{ds} seed {seed}',flush=True)
            ex,L=make_explainer(ds,hp,splits,seed);info=fit(ex,L,hp,run)
            data={s:collect(ex,d) for s,d in splits.items()};exact,lookup=frozen_rules(ex.state_dict());rule_error=None
            try:rules=train_val_formulas(ex,data['TRAIN'],data['VAL'])
            except Exception as err:rules=None;rule_error=repr(err);print('Train/val formula extraction failed:',rule_error,flush=True)
            rows=[]
            for s,d in data.items():
                try:res,clusters=evaluate(ex,d,ds,s,count_masks(root,ds,s),rules,lookup)
                except Exception as err:
                    if rules is None:raise
                    # Keep exact model-derived evaluation separate if heuristic rule scoring fails.
                    rule_error=repr(err);res,clusters=evaluate(ex,d,ds,s,count_masks(root,ds,s),None,lookup)
                csv_write(run/f'{s.lower()}_clusters.csv',clusters);rows.append(dict(seed=seed,num_prototypes=hp['num_prototypes'],**info,**res));
            # Save selected representatives for inspection; include feature labels and original local component ID.
            import matplotlib.pyplot as plt
            import networkx as nx
            from .checkpoint_audit import ATOM,ROLE
            d=data['TEST'];ds_test=splits['TEST']['ds'];fig,axes=plt.subplots(1,len(ex.prototype_vectors),figsize=(3.5*len(ex.prototype_vectors),3.5),squeeze=False);rep=[]
            for i,ax in enumerate(axes[0]):
                ix=np.flatnonzero(d['assign']==i);ax.axis('off')
                if not len(ix):ax.set_title(f'p{i}: unused');continue
                j=int(ix[np.argmin(d['dist'][ix,i])]);g=nx.Graph();g.add_nodes_from(range(ds_test[j].num_nodes));g.add_edges_from(ds_test[j].edge_index.T.tolist());attrs=None if ds=='BAMultiShapes' else dict(enumerate([(ATOM if ds=='Mutagenicity' else ROLE)[v] for v in ds_test[j].x.argmax(-1).tolist()]));nx.draw_networkx(g,nx.spring_layout(g,seed=42),ax=ax,node_size=230,font_size=7,labels=attrs,with_labels=attrs is not None);ax.set_title(f'p{i} / {NAMES[ds][d["labels"][j]]} / n={len(ix)}');rep.append(dict(prototype=i,component_id=j,annotation=NAMES[ds][d['labels'][j]],distance=float(d['dist'][j,i])))
            fig.tight_layout();fig.savefig(run/'test_representatives.png',dpi=150);plt.close(fig);csv_write(run/'test_representatives.csv',rep)
            csv_write(run/'metrics.csv',rows);(run/'rules.json').write_text(json.dumps(dict(exact_truth_table=exact,train_val_extracted=None if rules is None else [str(r) for r in rules],heuristic_error=rule_error,seconds=time.perf_counter()-start),indent=2));print(rows[-1],flush=True)
    # Include any completed seed from prior dataset-specific calls.
    rows=[]
    for f in sorted(out.glob('*/seed_*/metrics.csv')):rows.extend(csv.DictReader(f.open()))
    csv_write(out/'all_metrics.csv',rows)
if __name__=='__main__':main()

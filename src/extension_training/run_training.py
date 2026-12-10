"""E8.2–4: paired checkpoint-policy comparison and validation-only factorial screen.
Run as a module from project root; requires the original-code adapter and E6-R modules.
No E6/E6-R artifacts are modified. Train CPU, original budget/patience/architecture.
"""
import argparse, csv, hashlib, importlib.metadata, json, math, platform, time
from pathlib import Path
import numpy as np
import torch
from .design import CONFIGS,POLICIES,SCREEN_SEEDS,CONFIRM_SEEDS,settings,checkpoint_key,select
from ..extension_datasets import glg, corrected_training as ct
from ..extension_datasets.coverage_audit import csv_write,count_masks
from ..extension_datasets.checkpoint_audit import frozen_rules
DS='BAMultiShapes'

def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')

def fit(ex,L,hp,out):
    keys={};states={};epochs={};history=[];start=time.perf_counter()
    for epoch in range(1,hp['num_epochs']):
        tr=ex.train_epoch(L['TRAIN'])
        with torch.no_grad():va=ex.train_epoch(L['VAL'],train=False)
        vl,tl,vf=float(va['loss']),float(tr['loss']),float(va['acc_overall'])
        if not all(math.isfinite(x) for x in (vl,tl,vf)):raise RuntimeError(f'Nonfinite metric at {epoch}')
        history.append(dict(epoch=epoch,train_loss=tl,val_loss=vl,train_fidelity=float(tr['acc_overall']),val_fidelity=vf,train_purity=float(tr['cluster_acc_mean']),val_purity=float(va['cluster_acc_mean'])))
        ex.temp-=(hp['ts']-hp['te'])/hp['num_epochs']
        for policy in POLICIES:
            key=checkpoint_key(vl,vf,epoch,policy)
            if policy not in keys or key<keys[policy]:
                keys[policy]=key;states[policy]={k:v.detach().clone().cpu() for k,v in ex.state_dict().items()};epochs[policy]=epoch
        if epoch%50==0:
            csv_write(out/'history.csv',history);print(f'epoch {epoch}: val_loss={vl:.5f}, val_fidelity={vf:.3f}',flush=True)
        if ex.early_stopping.on_epoch_end(epoch,vl):break
    if not states:raise RuntimeError('No checkpoint')
    csv_write(out/'history.csv',history)
    for policy,state in states.items():torch.save(state,out/f'best_{policy}.pt')
    return states,epochs,history,dict(epochs_run=epoch,stop_reason='early_stopping' if ex.early_stopping.stop_training else 'epoch_limit',training_seconds=time.perf_counter()-start)

def run_one(config,seed,stage,base,splits,root,out):
    run=out/stage/config/f'seed_{seed}';run.mkdir(parents=True,exist_ok=True);hp=settings(base,config)
    marker=run/'complete.json';expected_splits=('VAL',) if stage=='screen' else ('TRAIN','VAL','TEST')
    if marker.exists():
        record=json.loads(marker.read_text());assert record['config']==hp and record['seed']==seed and record['stage']==stage
        rows=read_csv(run/'metrics.csv');assert {(r['policy'],r['split']) for r in rows}=={(p,s) for p in POLICIES for s in expected_splits} and len(rows)==len(POLICIES)*len(expected_splits)
        assert all((run/f'best_{p}.pt').is_file() for p in POLICIES) and (run/'history.csv').is_file()
        print('Reuse completed',stage,config,seed,flush=True);return rows
    write_json(run/'config.json',hp);print(stage,config,seed,flush=True)
    ex,L=ct.make_explainer(DS,hp,splits,seed);states,epochs,history,info=fit(ex,L,hp,run)
    rows=[]
    for policy in POLICIES:
        ex.load_state_dict(states[policy]);_,lookup=frozen_rules(ex.state_dict());epoch=epochs[policy];h=history[epoch-1]
        for split in expected_splits:
            d=ct.collect(ex,splits[split]);r,_=ct.evaluate(ex,d,DS,split,count_masks(root,DS,split),None,lookup)
            if split=='VAL':assert abs(r['conditional_len_fidelity']-h['val_fidelity'])<1e-6,(r,h)
            # Exact model-derived fidelity/accuracy; heuristic rule extraction is covered by E9.
            for k in ('train_val_rule_fidelity','train_val_rule_accuracy'):r.pop(k,None)
            rows.append(dict(config=config,policy=policy,seed=seed,stage=stage,selected_epoch=epoch,selected_val_loss=h['val_loss'],selected_val_fidelity=h['val_fidelity'],**info,**r))
    csv_write(run/'metrics.csv',rows);write_json(marker,dict(config=hp,seed=seed,stage=stage))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['screen','confirm'],required=True);p.add_argument('--threads',type=int,default=2);a=p.parse_args();root=a.upstream.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(a.threads)
    glg.setup(root);base=glg.load_config(DS);assert base['num_epochs']==2000 and base['num_prototypes']==6
    env=dict(python=platform.python_version(),torch=torch.__version__,platform=platform.platform(),threads=a.threads,device='cpu',versions={p:importlib.metadata.version(p) for p in ['torch-geometric','torch-explain','numpy','networkx','scikit-learn','sympy']},config=base,screen_seeds=SCREEN_SEEDS,confirm_seeds=CONFIRM_SEEDS,variants=CONFIGS)
    # Normalize tuples before exact comparison. Avoid pooling results from different runtimes.
    env=json.loads(json.dumps(env));ep=out/'environment.json'
    if ep.exists():assert json.loads(ep.read_text())==env,'Environment/config changed; use a new output directory.'
    else:write_json(ep,env)
    # The reader constructs all splits, but screening never evaluates or selects using TEST.
    splits=glg.load_splits(DS,base)
    screen=out/'screen_metrics.csv';lock=out/'selection.json'
    if a.stage=='screen':
        if lock.exists():
            assert hashlib.sha256(screen.read_bytes()).hexdigest()==json.loads(lock.read_text())['screen_sha256'];print('Selection already locked.');return
        rows=[]
        for c in CONFIGS:
            for s in SCREEN_SEEDS:rows.extend(run_one(c,s,'screen',base,splits,root,out))
        csv_write(screen,rows);winner,table=select(rows);csv_write(out/'screen_summary.csv',table)
        write_json(lock,dict(winner=winner,screen_sha256=hashlib.sha256(screen.read_bytes()).hexdigest(),criterion='Mean validation fidelity across screen seeds; tie order baseline, lr2, r1half, lr2_r1half; loss before fidelity. No test evaluation.'))
        print('LOCKED:',winner,flush=True)
    else:
        assert lock.is_file() and screen.is_file(),'Finish screening first'
        selection=json.loads(lock.read_text());assert hashlib.sha256(screen.read_bytes()).hexdigest()==selection['screen_sha256']
        winner,_=select(read_csv(screen));assert winner==selection['winner'];rows=[]
        for c in dict.fromkeys(['baseline',winner['config']]):
            for s in CONFIRM_SEEDS:rows.extend(run_one(c,s,'confirm',base,splits,root,out))
        csv_write(out/'confirmation_metrics.csv',rows)
        print('Confirmation complete. Do not reselect using these test outcomes.',flush=True)
if __name__=='__main__':main()

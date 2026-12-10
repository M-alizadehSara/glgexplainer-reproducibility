"""Verify the reproduced E9 and E9-R outputs against archived evidence."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sympy import sympify, symbols

def verify(repo,out):
    original=repo/'results/extension_interpretability'
    counts=pd.read_csv(out/'prototype_counts.csv').query("family=='checkpoint'")
    old=pd.read_csv(original/'prototype_motif_counts.csv');names=list(old.columns[1:-1]);assert np.array_equal(counts[names].to_numpy(),old[names].to_numpy());assert np.array_equal(counts['count'],old['Total'])
    rules=pd.read_csv(out/'rules_complexity.csv').query("family=='checkpoint'");old_rules=[x.split(': ',1)[1] for x in (original/'learned_rules.txt').read_text().splitlines()];syms=symbols('p0:6')
    import itertools
    for bits in itertools.product([False,True],repeat=6):
        sub=dict(zip(syms,bits));assert [bool(sympify(x).subs(sub)) for x in old_rules]==[bool(sympify(x).subs(sub)) for x in rules.rule]
    models=pd.read_csv(out/'model_metrics.csv');assert len(models)==18 and np.allclose(models.fidelity,models.saved_fidelity,atol=1e-5) and np.allclose(models.purity,models.saved_purity,atol=1e-5)
    sweep=pd.read_csv(out/'fine_threshold.csv');old_sweep=pd.read_csv(original/'cutoff_sweep.csv');assert len(sweep)==16 and np.allclose(sweep[['multiplier','retained','coverage','fidelity']].to_numpy(),old_sweep.to_numpy()/[1,1,100,100]);assert np.allclose(sweep.caf,sweep.coverage*sweep.fidelity)
    graph=pd.read_csv(out/'checkpoint_graph_audit.csv');assert len(graph)==100 and graph.graph_id.nunique()==100
    # Saved labels, rather than names of generator functions, determine class semantics.
    two={'House + grid','House + wheel','Wheel + grid'};assert np.array_equal(graph['gt'].to_numpy(),graph.full_detected_motifs.isin(two).astype(int).to_numpy());assert not any({3,5}<=set(json.loads(x)) for x in graph.present)
    failures=pd.read_csv(out/'failure_cases.csv');assert set(failures.graph_id)=={350,592};assert len(failures)==2
    pairs=pd.read_csv(out/'pairwise_stability.csv');assert len(pairs)==76;assert len(pairs[pairs.k_a==pairs.k_b])==22
    print('Verified: 18 checkpoint replays, 120 motif assignments, 64 Boolean combinations, 16 thresholds, 100 source graphs, 2 failures, 76 model pairs.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();verify(a.project,a.out)

"""Verify saved E6-R artifacts and generate the HIN comparison figure.

Run from project root: python -m src.extension_datasets.report_audit
This does not load model weights or retrain; it checks saved outputs.
"""
from pathlib import Path
import csv
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results' / 'extension_refinement_corrected'
DATASETS = ('BAMultiShapes', 'Mutagenicity', 'HIN')
FIELDS = ('conditional_len_fidelity', 'exact_rule_accuracy', 'purity',
          'coverage_adjusted_fidelity', 'train_val_rule_fidelity', 'train_val_rule_accuracy')

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-7), (a, b)

def main():
    all_rows = read(RESULTS / 'all_metrics.csv')
    indexed = {(r['dataset'], int(r['seed']), r['split']): r for r in all_rows}
    assert len(indexed) == len(all_rows) == 45
    summary = {r['dataset']: r for r in read(RESULTS / 'summary.csv')}
    expected_masks = {'BAMultiShapes': (800,100,100), 'Mutagenicity': (3469,434,434), 'HIN': (1408,140,212)}
    for ds in DATASETS:
        test_rows = []
        for seed in range(42,47):
            folder = RESULTS / ds / f'seed_{seed}'
            assert (folder/'best.pt').stat().st_size > 0
            hist = read(folder/'history.csv')
            best = min(hist, key=lambda x: float(x['val_loss']))
            rules = json.loads((folder/'rules.json').read_text())
            assert rules['heuristic_error'] is None and len(rules['train_val_extracted']) == 2
            rows = read(folder/'metrics.csv')
            assert {r['split'] for r in rows} == {'TRAIN','VAL','TEST'}
            for r in rows:
                split = r['split']
                assert int(r['seed']) == seed and r['dataset'] == ds
                assert int(r['best_epoch']) == int(best['epoch'])
                close(r['best_val_loss'], best['val_loss'])
                assert r == indexed[ds, seed, split]
                assert int(r['raw_masks']) == expected_masks[ds][('TRAIN','VAL','TEST').index(split)]
                close(r['coverage'], int(r['evaluated_graphs'])/int(r['raw_masks']))
                close(r['coverage_adjusted_fidelity'], float(r['coverage'])*float(r['conditional_len_fidelity']))
                if split == 'TEST':
                    close(r['train_val_rule_fidelity'], r['conditional_len_fidelity'])
                    close(r['train_val_rule_accuracy'], r['exact_rule_accuracy'])
                clusters = read(folder/f'{split.lower()}_clusters.csv')
                purity = [float(c['purity']) for c in clusters if int(c['count'])]
                close(r['purity'], statistics.mean(purity))
                if split == 'TEST':
                    test_rows.append(r)
        assert len(test_rows) == 5
        for field in FIELDS:
            vals = [float(r[field]) for r in test_rows]
            close(summary[ds][field+'_mean'], statistics.mean(vals))
            close(summary[ds][field+'_sd'], statistics.stdev(vals))
        print(ds, 'verified: 5 runs; fidelity', round(100*float(summary[ds]['conditional_len_fidelity_mean']),2), '%')
    print('Verified 45 split records, 15 checkpoint files and all summary metrics.')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = ['M','N','NA','PAT','NP','MN','MP','OTHERS']
    colors = ['#365f91','#49a078','#a8c1e5','#e7a34c','#b05c85','#8c79b8','#73a5aa','#b7b7b7']
    paths = [ROOT/'results/extension_refinement/HIN_checkpoint_clusters.csv', RESULTS/'HIN/seed_44/test_clusters.csv']
    fig, axes = plt.subplots(2,1,figsize=(6,4.3),sharex=True)
    for ax,path,title in zip(axes,paths,['Supplied checkpoint','Corrected seed 44']):
        d = read(path)
        labels = [r['prototype'] for r in d]
        left = [0]*len(d)
        for col,color in zip(cols,colors):
            v = [int(r[col]) for r in d]
            ax.barh(labels,v,left=left,label=col,color=color,height=.65)
            left = [a+b for a,b in zip(left,v)]
        ax.set_ylabel('Prototype'); ax.set_title(title,fontsize=11,loc='left')
        ax.invert_yaxis(); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True)
    axes[-1].set_xlabel('Number of annotated components')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels,ncol=4,loc='lower center',frameon=False,fontsize=9)
    fig.tight_layout(rect=[0,.12,1,1])
    fig.savefig(ROOT/'report/hin_clusters_comparison.pdf',bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()

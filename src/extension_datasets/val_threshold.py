"""E10-C: choose the mask-threshold multiplier on VALIDATION, report it on TEST.

E3/E6-C swept thresholds on TEST only (descriptive). Here the multiplier is selected
on the validation split with two competing criteria and the selected value is then
frozen and evaluated once on TEST:
  * max_val_fidelity : the naive criterion (maximise conditional fidelity)
  * max_val_caf      : our criterion (maximise coverage-adjusted fidelity, CAF)
Ties are broken towards the original threshold (multiplier closest to 1.0).
Models are frozen (authors' checkpoint and, optionally, the 15 E6-R checkpoints);
no training, no test labels used for selection.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from .coverage_audit import DATASETS, count_masks, reader_module, read_scaled, csv_write
from .checkpoint_audit import evaluate

GRID = (0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5)


def sweep(le, root, ds, hp, state, split, grid, cache):
    rows = []
    for f in grid:
        key = (ds, split, f)
        if key not in cache:  # mask reading is the slow part; reuse across checkpoints
            cache[key] = read_scaled(le, ds, split, hp, f)
        adj, y, bel, labels, emb = cache[key]
        res, _ = evaluate(state, ds, adj, y, bel, labels, emb, count_masks(root, ds, split))
        res.pop('formulas', None)
        rows.append(dict(split=split, threshold_multiplier=f, **res))
    return rows


def pick(rows, metric):
    ok = [r for r in rows if r[metric] is not None]
    return max(ok, key=lambda r: (round(r[metric], 6), -abs(r['threshold_multiplier'] - 1.0)))['threshold_multiplier']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--upstream', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--datasets', nargs='+', default=list(DATASETS))
    p.add_argument('--corrected', help='E6-R results dir (results/extension_refinement_corrected); adds its 15 checkpoints')
    p.add_argument('--grid', nargs='+', type=float, default=GRID)
    a = p.parse_args()
    root = Path(a.upstream).resolve(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); start = time.perf_counter()
    le = reader_module(root, joint_labels=True); cache = {}; sweeps = []; selected = []
    for ds in a.datasets:
        hp = json.loads((root / 'config' / f'{ds}_params.json').read_text())
        models = [('authors_checkpoint', root / 'trained_models' / f'{ds}.pt')]
        if a.corrected:
            models += [(d.name, d / 'best.pt') for d in sorted((Path(a.corrected) / ds).glob('seed_*'))]
        for name, path in models:
            state = torch.load(path, map_location='cpu', weights_only=True)
            rows = {s: sweep(le, root, ds, hp, state, s, a.grid, cache) for s in ('VAL', 'TEST')}
            for s in rows:
                for r in rows[s]:
                    sweeps.append(dict(dataset=ds, model=name, **r))
            test = {r['threshold_multiplier']: r for r in rows['TEST']}
            for crit, metric in (('default', None), ('max_val_fidelity', 'conditional_len_fidelity'), ('max_val_caf', 'coverage_adjusted_fidelity')):
                f = 1.0 if metric is None else pick(rows['VAL'], metric)
                t = test[f]
                selected.append(dict(dataset=ds, model=name, criterion=crit, selected_multiplier=f,
                                     test_conditional_fidelity=t['conditional_len_fidelity'], test_coverage=t['coverage'],
                                     test_caf=t['coverage_adjusted_fidelity'], test_purity=t['purity'], test_accuracy=t['accuracy']))
                print(selected[-1], flush=True)
            csv_write(out / 'threshold_sweep_val_test.csv', sweeps); csv_write(out / 'threshold_selected.csv', selected)
    summarise(selected, out)
    (out / 'environment.json').write_text(json.dumps(dict(seconds=time.perf_counter() - start, torch=torch.__version__, grid=list(a.grid),
        protocol='Frozen models; multiplier selected on VAL (fidelity vs CAF), evaluated once on TEST.'), indent=2))


def summarise(selected, out):
    import matplotlib.pyplot as plt
    rows = []
    for ds in dict.fromkeys(r['dataset'] for r in selected):
        for crit in ('default', 'max_val_fidelity', 'max_val_caf'):
            for group, keep in (('authors_checkpoint', lambda m: m == 'authors_checkpoint'), ('E6-R seeds', lambda m: m != 'authors_checkpoint')):
                rr = [r for r in selected if r['dataset'] == ds and r['criterion'] == crit and keep(r['model'])]
                if not rr: continue
                def ms(k):
                    v = [r[k] for r in rr if r[k] is not None]
                    return (float(np.mean(v)) if v else None, float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
                row = dict(dataset=ds, models=group, n=len(rr), criterion=crit,
                           multipliers=' '.join(str(r['selected_multiplier']) for r in rr))
                for k in ('test_conditional_fidelity', 'test_coverage', 'test_caf', 'test_purity'):
                    row[k + '_mean'], row[k + '_sd'] = ms(k)
                rows.append(row)
    csv_write(out / 'threshold_selection_summary.csv', rows)
    # Figure: test CAF and conditional fidelity per criterion (E6-R seeds if present, else checkpoint)
    dss = list(dict.fromkeys(r['dataset'] for r in rows)); crits = ['default', 'max_val_fidelity', 'max_val_caf']
    labels = {'default': 'default (1.0)', 'max_val_fidelity': 'val-selected: fidelity', 'max_val_caf': 'val-selected: CAF'}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (k, title) in zip(axes, (('test_conditional_fidelity', 'Test conditional fidelity'), ('test_caf', 'Test coverage-adjusted fidelity'))):
        w = 0.26
        for i, c in enumerate(crits):
            vals, errs = [], []
            for ds in dss:
                r = [x for x in rows if x['dataset'] == ds and x['criterion'] == c and x['models'] == 'E6-R seeds'] or \
                    [x for x in rows if x['dataset'] == ds and x['criterion'] == c]
                vals.append(100 * (r[0][k + '_mean'] or 0)); errs.append(100 * r[0][k + '_sd'])
            ax.bar(np.arange(len(dss)) + (i - 1) * w, vals, w, yerr=errs, capsize=2, label=labels[c])
        ax.set_xticks(range(len(dss))); ax.set_xticklabels(dss); ax.set_title(title, fontsize=10); ax.set_ylim(0, 105)
    axes[0].set_ylabel('%'); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, fontsize=8, frameon=False); fig.tight_layout(rect=[0, .08, 1, 1])
    fig.savefig(out / 'threshold_selection.pdf'); fig.savefig(out / 'threshold_selection.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    main()

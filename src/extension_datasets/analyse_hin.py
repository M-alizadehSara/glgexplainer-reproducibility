"""E10-A / E10-B analysis: HIN purity across many seeds, and prototype count K selected on validation.

Reads any number of result roots produced by corrected_training.py (E6-R folder, new seed runs,
K-sweep runs), collects every <root>/HIN*/seed_*/metrics.csv and writes:
  hin_seed_purity.pdf/png   distribution of test purity for K=4 vs. paper (78%) and authors' checkpoint (77.89%)
  hin_seed_summary.csv      one row per K=4 seed + selections (best val fidelity, min val loss)
  hin_k_summary.csv         mean +- SD per K on VAL and TEST, and the K chosen by mean validation fidelity
"""
import argparse, csv
from pathlib import Path
import numpy as np

PAPER, CKPT = 0.78, 0.7789


def load(roots):
    runs = {}
    for root in roots:
        for f in sorted(Path(root).glob('HIN*/seed_*/metrics.csv')):
            rows = list(csv.DictReader(f.open()))
            by = {r['split']: r for r in rows}
            k = int(rows[0].get('num_prototypes') or 4)
            seed = int(rows[0]['seed'])
            if (k, seed) in runs:
                continue  # first root wins (avoid double counting)
            runs[(k, seed)] = dict(K=k, seed=seed, path=str(f.parent), best_val_loss=float(rows[0]['best_val_loss']),
                **{f'{s.lower()}_{m}': float(by[s][m]) for s in ('VAL', 'TEST') for m in
                   ('conditional_len_fidelity', 'purity', 'coverage_adjusted_fidelity', 'concepts_used')})
    return runs


def write(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser(); p.add_argument('roots', nargs='+'); p.add_argument('--out', required=True); a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); runs = load(a.roots)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

    # ---------- E10-A: many seeds, K = 4 ----------
    k4 = sorted([r for r in runs.values() if r['K'] == 4], key=lambda r: r['seed'])
    pur = np.array([r['test_purity'] for r in k4])
    best_fid = max(k4, key=lambda r: (r['val_conditional_len_fidelity'], -r['best_val_loss']))
    best_loss = min(k4, key=lambda r: r['best_val_loss'])
    rows = [dict(seed=r['seed'], val_fidelity=r['val_conditional_len_fidelity'], best_val_loss=r['best_val_loss'],
                 test_fidelity=r['test_conditional_len_fidelity'], test_purity=r['test_purity'], val_purity=r['val_purity'],
                 test_caf=r['test_coverage_adjusted_fidelity'], concepts_used=r['test_concepts_used']) for r in k4]
    stats = dict(n_seeds=len(k4), purity_mean=pur.mean(), purity_sd=pur.std(ddof=1), purity_min=pur.min(), purity_max=pur.max(),
                 purity_median=float(np.median(pur)), n_ge_paper=int((pur >= PAPER).sum()),
                 selected_by_val_fidelity_seed=best_fid['seed'], selected_by_val_fidelity_purity=best_fid['test_purity'],
                 selected_by_min_val_loss_seed=best_loss['seed'], selected_by_min_val_loss_purity=best_loss['test_purity'],
                 fidelity_mean=np.mean([r['test_conditional_len_fidelity'] for r in k4]),
                 fidelity_sd=np.std([r['test_conditional_len_fidelity'] for r in k4], ddof=1))
    write(out / 'hin_seed_summary.csv', rows); write(out / 'hin_seed_stats.csv', [stats])
    print('E10-A', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()})

    fig, ax = plt.subplots(figsize=(4.3, 2.4))
    ax.hist(100 * pur, bins=np.arange(40, 92, 3), color='#7aa6c2', edgecolor='white', label=f'retrained, {len(k4)} seeds')
    ax.axvline(100 * PAPER, color='#c0392b', ls='--', label='paper (78%)')
    ax.axvline(100 * CKPT, color='black', ls=':', label='authors\' checkpoint (77.9%)')
    ax.axvline(100 * pur.mean(), color='#2c3e50', lw=1.5, label=f'our mean ({100*pur.mean():.1f}%)')
    ax.set(xlabel='HIN test concept purity (%)', ylabel='seeds'); ax.legend(fontsize=7, loc='upper left'); fig.tight_layout()
    fig.savefig(out / 'hin_seed_purity.pdf'); fig.savefig(out / 'hin_seed_purity.png', dpi=180); plt.close(fig)

    # ---------- E10-B: K sweep (only seeds present for every K are compared) ----------
    ks = sorted({r['K'] for r in runs.values()})
    common = sorted(set.intersection(*[{r['seed'] for r in runs.values() if r['K'] == k} for k in ks]))
    if len(ks) > 1 and common:
        krows = []
        for k in ks:
            rr = [runs[(k, s)] for s in common]
            row = dict(K=k, seeds=' '.join(map(str, common)))
            for m in ('val_conditional_len_fidelity', 'val_purity', 'test_conditional_len_fidelity', 'test_purity',
                      'test_coverage_adjusted_fidelity', 'test_concepts_used'):
                v = np.array([r[m] for r in rr]); row[m + '_mean'] = v.mean(); row[m + '_sd'] = v.std(ddof=1)
            krows.append(row)
        chosen = max(krows, key=lambda r: r['val_conditional_len_fidelity_mean'])['K']
        for r in krows: r['selected_by_val_fidelity'] = r['K'] == chosen
        write(out / 'hin_k_summary.csv', krows)
        for r in krows:
            print('E10-B K=%d  val_fid %.3f±%.3f  test_fid %.3f±%.3f  test_purity %.3f±%.3f  concepts %.1f %s' % (
                r['K'], r['val_conditional_len_fidelity_mean'], r['val_conditional_len_fidelity_sd'], r['test_conditional_len_fidelity_mean'],
                r['test_conditional_len_fidelity_sd'], r['test_purity_mean'], r['test_purity_sd'], r['test_concepts_used_mean'],
                '<- selected on val' if r['selected_by_val_fidelity'] else ''))
        fig, ax = plt.subplots(figsize=(4.6, 2.8))
        x = np.arange(len(ks))
        for i, (m, lab) in enumerate((('test_conditional_len_fidelity', 'test fidelity'), ('test_purity', 'test purity'))):
            ax.bar(x + (i - .5) * .38, [100 * r[m + '_mean'] for r in krows], .38, yerr=[100 * r[m + '_sd'] for r in krows], capsize=2, label=lab)
        ax.axhline(100 * PAPER, color='#c0392b', ls='--', lw=1, label='paper purity')
        ax.set_xticks(x); ax.set_xticklabels([f'K={k}' + (' *' if k == chosen else '') for k in ks]); ax.set_ylabel('%'); ax.set_ylim(0, 122)
        ax.legend(fontsize=7, loc='upper center', ncol=3, frameon=False); ax.set_title(f'HIN, seeds {common[0]}–{common[-1]} (* = chosen on val)', fontsize=9); fig.tight_layout()
        fig.savefig(out / 'hin_k_sweep.pdf'); fig.savefig(out / 'hin_k_sweep.png', dpi=180); plt.close(fig)


if __name__ == '__main__':
    main()

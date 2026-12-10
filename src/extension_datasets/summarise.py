"""Summary table and robustness plots for the cross-dataset experiments.

Usage (from the repository root):
    python -m src.extension_datasets.summarise --results results/extension_datasets
Writes summary.csv, summary.md, cross_dataset.png and seed_spread.png into --results.
"""
import argparse
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DATASETS = ["BAMultiShapes", "Mutagenicity", "HIN"]
# Paper, Table 2 (mean ± sd over 5 seeds; purity: selected run, ± across clusters)
PAPER = {
    "BAMultiShapes": dict(fid_train=(0.96, 0.03), fid_test=(0.96, 0.03), acc_train=(0.92, 0.03), acc_test=(0.96, 0.03), purity=(0.87, 0.24)),
    "Mutagenicity": dict(fid_train=(0.82, 0.00), fid_test=(0.81, 0.01), acc_train=(0.78, 0.00), acc_test=(0.79, 0.01), purity=(1.00, 0.00)),
    "HIN": dict(fid_train=(0.89, 0.00), fid_test=(0.85, 0.02), acc_train=(0.86, 0.01), acc_test=(0.85, 0.02), purity=(0.78, 0.18)),
}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
TEXT, TEXT2 = "#191919", "#666666"


def sd(v):
    return statistics.stdev(v) if len(v) > 1 else 0.0


def load(results):
    out = {}
    for ds in DATASETS:
        p = os.path.join(results, ds, "metrics.json")
        if os.path.exists(p):
            out[ds] = json.load(open(p))
    return out


def get(rows, exp, split, seed=None):
    return [r for r in rows if r["experiment"] == exp and r["split"] == split and (seed is None or r["seed"] == seed)]


def summarise(data):
    table = []
    for ds, rows in data.items():
        ck = {s: get(rows, "checkpoint", s)[0] for s in ["TRAIN", "TEST"]}
        seeds = sorted({r["seed"] for r in rows if r["experiment"] == "retrain_original"})
        tr = {s: [get(rows, "retrain_original", s, k)[0] for k in seeds] for s in ["TRAIN", "VAL", "TEST"]}
        best = max(range(len(seeds)), key=lambda i: tr["VAL"][i]["len_fidelity"])   # paper's selection rule
        val_fids = [round(r["len_fidelity"], 3) for r in tr["VAL"]]
        table.append(dict(
            dataset=ds, n_seeds=len(seeds), seeds=",".join(map(str, seeds)),
            paper_fid_test=PAPER[ds]["fid_test"][0], paper_acc_test=PAPER[ds]["acc_test"][0], paper_purity=PAPER[ds]["purity"][0],
            ckpt_fid_train=ck["TRAIN"]["len_fidelity"], ckpt_fid_test=ck["TEST"]["len_fidelity"],
            ckpt_acc_train=ck["TRAIN"]["accuracy"], ckpt_acc_test=ck["TEST"]["accuracy"],
            ckpt_purity=ck["TEST"]["purity"], ckpt_purity_sd_clusters=ck["TEST"]["purity_sd_clusters"],
            fid_train_mean=statistics.mean(r["len_fidelity"] for r in tr["TRAIN"]), fid_train_sd=sd([r["len_fidelity"] for r in tr["TRAIN"]]),
            fid_test_mean=statistics.mean(r["len_fidelity"] for r in tr["TEST"]), fid_test_sd=sd([r["len_fidelity"] for r in tr["TEST"]]),
            acc_train_mean=statistics.mean(r["accuracy"] for r in tr["TRAIN"]), acc_train_sd=sd([r["accuracy"] for r in tr["TRAIN"]]),
            acc_test_mean=statistics.mean(r["accuracy"] for r in tr["TEST"]), acc_test_sd=sd([r["accuracy"] for r in tr["TEST"]]),
            purity_mean=statistics.mean(r["purity"] for r in tr["TEST"]), purity_sd=sd([r["purity"] for r in tr["TEST"]]),
            purity_bestval=tr["TEST"][best]["purity"], purity_bestval_sd_clusters=tr["TEST"][best]["purity_sd_clusters"],
            bestval_seed=seeds[best], val_fidelity_per_seed=val_fids,
            formula_equals_len=all(abs(r["len_fidelity"] - r["formula_fidelity"]) < 1e-6 for r in tr["TEST"]),
            test_fid_per_seed=[round(r["len_fidelity"], 3) for r in tr["TEST"]],
            test_purity_per_seed=[round(r["purity"], 3) for r in tr["TEST"]],
            epochs_per_seed=[r.get("epochs_run") for r in tr["TEST"]],
        ))
    return table


def write_tables(table, results):
    import csv
    with open(os.path.join(results, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0].keys())); w.writeheader(); w.writerows(table)
    f2 = lambda m, s: f"{m:.2f} ± {s:.2f}"
    lines = ["# Cross-dataset reproduction (authors' original code)", "",
             "Test split. Fidelity and Accuracy: mean ± sample sd over seeds. Purity: mean ± sd over seeds; "
             "'best-val' = run with the highest validation fidelity, ± across clusters (the paper's convention).", "",
             "| Dataset | Source | Fidelity | Accuracy | Purity |", "|---|---|---|---|---|"]
    for t in table:
        p = PAPER[t["dataset"]]
        lines += [f"| {t['dataset']} | Paper | {f2(*p['fid_test'])} | {f2(*p['acc_test'])} | {f2(*p['purity'])} (best-val) |",
                  f"| | Authors' checkpoint | {t['ckpt_fid_test']:.2f} | {t['ckpt_acc_test']:.2f} | {t['ckpt_purity']:.2f} ± {t['ckpt_purity_sd_clusters']:.2f} |",
                  f"| | Retrained, {t['n_seeds']} seeds | {f2(t['fid_test_mean'], t['fid_test_sd'])} | {f2(t['acc_test_mean'], t['acc_test_sd'])} | "
                  f"{f2(t['purity_mean'], t['purity_sd'])} (best-val: {t['purity_bestval']:.2f} ± {t['purity_bestval_sd_clusters']:.2f}) |"]
    lines += ["", "Per-seed details:", ""]
    for t in table:
        lines.append(f"- **{t['dataset']}** (seeds {t['seeds']}): test fidelity {t['test_fid_per_seed']}, test purity {t['test_purity_per_seed']}, "
                     f"validation fidelity {t['val_fidelity_per_seed']}, epochs {t['epochs_per_seed']}; "
                     f"formula fidelity = E-LEN fidelity in all runs: {t['formula_equals_len']}.")
    open(os.path.join(results, "summary.md"), "w").write("\n".join(lines) + "\n")


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color="#eeeeee", linewidth=0.8); ax.set_axisbelow(True)


def plot_cross(table, data, results):
    metrics = [("Fidelity (test)", "fid_test", "ckpt_fid_test", "len_fidelity"),
               ("Accuracy (test)", "acc_test", "ckpt_acc_test", "accuracy"),
               ("Concept purity (test)", "purity", "ckpt_purity", "purity")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(table)); w = 0.26
    for ax, (title, pk, ck, rk) in zip(axes, metrics):
        style(ax)
        paper = [PAPER[t["dataset"]][pk][0] for t in table]
        ckpt = [t[ck] for t in table]
        per_seed = [[r[rk] for r in get(data[t["dataset"]], "retrain_original", "TEST")] for t in table]
        mean = [np.mean(v) for v in per_seed]; err = [sd(v) for v in per_seed]
        b0 = ax.bar(x - w - 0.02, paper, w, color="white", edgecolor=GRAY, hatch="///", linewidth=1, label="Paper")
        b1 = ax.bar(x, ckpt, w, color=BLUE, label="Authors' checkpoint")
        b2 = ax.bar(x + w + 0.02, mean, w, color=ORANGE, label="Retrained (mean ± sd)", yerr=err,
                    error_kw=dict(ecolor=TEXT2, capsize=3, lw=1))
        for i, v in enumerate(per_seed):   # individual seeds
            ax.scatter(np.full(len(v), x[i] + w + 0.02) + np.linspace(-0.06, 0.06, len(v)), v, s=14,
                       color="white", edgecolor=TEXT, linewidth=0.8, zorder=3)
        for bars, vals in [(b0, paper), (b1, ckpt), (b2, mean)]:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, 0.02, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=8, color=TEXT, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels([t["dataset"].replace("BAMultiShapes", "BAMulti-\nShapes") for t in table], color=TEXT)
        ax.set_ylim(0, 1.05); ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower left", ncol=3, bbox_to_anchor=(0.01, 0.0))
    fig.text(0.99, 0.015, "Dots = individual seeds. Paper purity: selected run (± across clusters, not shown).",
             ha="right", fontsize=8, color=TEXT2)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(results, "cross_dataset.png"), dpi=150); fig.savefig(os.path.join(results, "cross_dataset.pdf"))
    plt.close(fig)


def plot_seeds(table, data, results):
    """Robustness view: test fidelity vs test purity for every retrained seed."""
    fig, axes = plt.subplots(1, len(table), figsize=(4.2 * len(table), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, table):
        style(ax)
        rows = get(data[t["dataset"]], "retrain_original", "TEST")
        fx = [r["len_fidelity"] for r in rows]; py = [r["purity"] for r in rows]
        ax.scatter(fx, py, s=60, color=ORANGE, edgecolor="white", linewidth=2, zorder=3, label="Retrained seed")
        # one label per position; seeds that land on the same point share it (e.g. "42, 46")
        groups = {}
        for r, a, b in zip(rows, fx, py):
            groups.setdefault((round(a, 2), round(b, 2)), []).append(str(r["seed"]))
        if len({k[0] for k in groups}) == 1 and len(groups) > 2:     # all seeds share one fidelity value
            ax.text(0.97, 0.05, f"all {len(rows)} seeds: test fidelity {fx[0]:.3f}", transform=ax.transAxes,
                    fontsize=8, color=TEXT2, ha="right")
        else:
            for (a, b), seeds_ in groups.items():
                ax.annotate(", ".join(seeds_), (a, b), textcoords="offset points", xytext=(6, 5), fontsize=8, color=TEXT2)
        ck = get(data[t["dataset"]], "checkpoint", "TEST")[0]
        ax.scatter([ck["len_fidelity"]], [ck["purity"]], s=70, marker="D", color=BLUE, edgecolor="white", linewidth=2,
                   zorder=4, label="Authors' checkpoint")
        p = PAPER[t["dataset"]]
        ax.scatter([p["fid_test"][0]], [p["purity"][0]], s=90, marker="*", color="white", edgecolor=TEXT, linewidth=1,
                   zorder=4, label="Paper")
        ax.set_title(t["dataset"], color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Test fidelity", color=TEXT2, fontsize=9)
        lo = min(fx + [ck["len_fidelity"], p["fid_test"][0]]) - 0.03; hi = max(fx + [ck["len_fidelity"], p["fid_test"][0]]) + 0.03
        ax.set_xlim(lo, min(1.01, hi)); ax.set_ylim(0.3, 1.05)
    axes[0].set_ylabel("Test concept purity", color=TEXT2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    plt.tight_layout()
    fig.savefig(os.path.join(results, "seed_spread.png"), dpi=150); fig.savefig(os.path.join(results, "seed_spread.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/extension_datasets")
    a = ap.parse_args()
    data = load(a.results)
    table = summarise(data)
    write_tables(table, a.results)
    plot_cross(table, data, a.results)
    plot_seeds(table, data, a.results)
    print(open(os.path.join(a.results, "summary.md")).read())

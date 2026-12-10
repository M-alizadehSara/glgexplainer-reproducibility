"""Cross-dataset reproduction of GLGExplainer (Table 2) with the authors' ORIGINAL code.

For each dataset: evaluate the authors' trained checkpoint, then retrain GLGExplainer from scratch
with several seeds using the authors' configuration (early stopping, patience 100). Reports
fidelity (E-LEN and formulas, vs the GNN's predictions), accuracy (formulas vs true labels) and
concept purity on TRAIN/VAL/TEST.

Usage (from the repository root):
    python -m src.extension_datasets.run_datasets --upstream /path/to/gnn_logic_global_expl \
        --datasets BAMultiShapes Mutagenicity HIN --seeds 42 43 44 45 46 \
        --out results/extension_datasets
"""
import argparse
import csv
import json
import os
import platform
import time

import torch

from . import glg


def flat_rows(ds, kind, seed, res, info=None):
    rows = []
    for split, m in res.items():
        r = dict(dataset=ds, experiment=kind, seed=seed, split=split)
        r.update({k: v for k, v in m.items() if k != "formulas"})
        r["formulas"] = " || ".join(m["formulas"])
        if info:
            r.update(info)
        rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True, help="authors' repository folder (gnn_logic_global_expl)")
    p.add_argument("--datasets", nargs="+", default=["BAMultiShapes", "Mutagenicity", "HIN"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--out", default="results/extension_datasets")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(a.threads)
    glg.setup(a.upstream)
    t_start = time.perf_counter()

    for ds in a.datasets:
        d_out = os.path.join(out, ds)
        os.makedirs(d_out, exist_ok=True)
        hp = glg.load_config(ds)
        splits = glg.load_splits(ds, hp)
        data_info = {s: {k: v for k, v in d.items() if k in ["n_explanations", "n_graphs", "gnn_accuracy"]}
                     for s, d in splits.items()}
        rows = []
        # (1) authors' trained checkpoint
        ex, L = glg.make_explainer(ds, hp, splits, 42)
        ex.load_state_dict(torch.load(f"../trained_models/{ds}.pt", map_location="cpu", weights_only=False))
        LT = glg.make_loaders(splits, "ds_true")
        res = {s: glg.metrics(ex, L[s], LT[s]) for s in ["TRAIN", "VAL", "TEST"]}
        rows += flat_rows(ds, "checkpoint", None, res)
        print(f"{ds} checkpoint: test fidelity {res['TEST']['len_fidelity']:.3f}, accuracy {res['TEST']['accuracy']:.3f}, "
              f"purity {res['TEST']['purity']:.3f}", flush=True)
        # (2) retraining with each seed
        for seed in a.seeds:
            t0 = time.perf_counter()
            ex, L, info = glg.train_one(ds, hp, splits, seed)
            LT = glg.make_loaders(splits, "ds_true")
            res = {s: glg.metrics(ex, L[s], LT[s]) for s in ["TRAIN", "VAL", "TEST"]}
            info["seconds"] = round(time.perf_counter() - t0, 1)
            rows += flat_rows(ds, "retrain_original", seed, res, info)
            print(f"{ds} seed {seed}: test fidelity {res['TEST']['len_fidelity']:.3f}, accuracy {res['TEST']['accuracy']:.3f}, "
                  f"purity {res['TEST']['purity']:.3f}, epochs {info['epochs_run']} ({info['seconds']}s)", flush=True)
        # save
        with open(os.path.join(d_out, "metrics.json"), "w") as f:
            json.dump(rows, f, indent=2)
        keys = sorted(set().union(*(r.keys() for r in rows)))
        with open(os.path.join(d_out, "metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
        with open(os.path.join(d_out, "config_used.json"), "w") as f:
            json.dump(dict(hyperparameters=hp, seeds=a.seeds, data=data_info), f, indent=2)

    import networkx, numpy, torch_geometric, torch_explain  # noqa: E401
    env = dict(platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
               torch_geometric=torch_geometric.__version__, numpy=numpy.__version__, networkx=networkx.__version__,
               torch_explain=getattr(torch_explain, "__version__", "unknown"), threads=a.threads,
               elapsed_seconds=round(time.perf_counter() - t_start, 1),
               note="Authors' original code with compatibility patches (src/extension_datasets/compat.py). "
                    "Seeds affect model initialisation only: the authors' GroupBatchSampler resets the global RNG to 42.")
    with open(os.path.join(out, "environment.json"), "w") as f:
        json.dump(env, f, indent=2)


if __name__ == "__main__":
    main()

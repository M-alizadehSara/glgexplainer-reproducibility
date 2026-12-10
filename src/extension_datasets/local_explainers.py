"""Optional extension: does GLGExplainer depend on the local explainer? (BAMultiShapes)

The authors do not provide the trained GNN f for BAMultiShapes, so we use our own f
(own_f/model.py: PyG port of the GCN in the original PGExplainer code; 98% agreement with
the original f). For a fair comparison, BOTH explainers explain THIS f:

  stage "explain": PGExplainer and GNNExplainer (PyG implementations) -> explanation files in the
                   authors' format under <upstream>/local_explanations/<EXPLAINER>/BAMultiShapes/OurGCN/
                   (resumable: existing files are skipped)
  stage "compare": diagnostics (graphs kept, motif labels of the extracted subgraphs) and
                   GLGExplainer trained on each set with identical hyperparameters and seeds.

Usage (from the repository root):
    python -m src.extension_datasets.local_explainers --upstream /path/to/gnn_logic_global_expl \
        --f-weights results/extension_datasets/f_bamultishapes.pt --stage all \
        --out results/extension_datasets/local_explainers
"""
import argparse
import contextlib
import io
import json
import os
import glob
import pickle
import time

import numpy as np
import torch

from . import glg

OUR_MODEL = "OurGCN"
MODEL_CONFIG = dict(mode="multiclass_classification", task_level="graph", return_type="raw")
PG_CONFIG = dict(epochs=5, lr=0.007, edge_size=0.0005, edge_ent=0.0)   # authors' BAMultiShapes settings (App. A.2.2)
GNNEXPL_CONFIG = dict(epochs=200, lr=0.01)                             # PyG defaults for the penalty coefficients


def out_path(upstream, explainer, split, g, pred):
    return os.path.join(upstream, "local_explanations", explainer, "BAMultiShapes", OUR_MODEL,
                        split, str(int(g.y)), f"{int(pred)}_{g.graph_id}.pkl")


def save_explanation(path, g, edge_mask):
    """Edge mask (one value per directed edge) -> symmetric 40x40 weighted adjacency, pickled like the authors' files."""
    W = np.zeros((g.num_nodes, g.num_nodes), dtype=np.float32)
    src, dst = g.edge_index.numpy()
    W[src, dst] = edge_mask.detach().cpu().numpy()
    W = (W + W.T) / 2
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(W, fh, protocol=3)


def stage_explain(upstream, f_weights, log):
    from torch_geometric.explain import Explainer, GNNExplainer, PGExplainer
    from .own_f.data import load_bamultishapes
    from .own_f.model import PGXGCN
    graphs, split_ids = load_bamultishapes(upstream)
    f = PGXGCN(); f.load_state_dict(torch.load(f_weights)); f.eval()
    pred_of = lambda g: f(g.x, g.edge_index).argmax(1).detach()

    # agreement with the original f (sanity check, logged)
    from torch_geometric.loader import DataLoader
    for s, ids in split_ids.items():
        b = next(iter(DataLoader([graphs[i] for i in ids], batch_size=len(ids))))
        with torch.no_grad():
            p = f(b.x, b.edge_index, b.batch).argmax(1)
        log[f"f_{s}"] = dict(accuracy=float((p == b.y).float().mean()), agreement_with_original_f=float((p == b.orig_pred).float().mean()))
    print("our f:", log, flush=True)

    # PGExplainer: train on TRAIN graphs, then explain all graphs
    t0 = time.time(); torch.manual_seed(0)
    pg = Explainer(model=f, algorithm=PGExplainer(**PG_CONFIG), explanation_type="phenomenon",
                   edge_mask_type="object", model_config=MODEL_CONFIG)
    for epoch in range(PG_CONFIG["epochs"]):
        loss = sum(pg.algorithm.train(epoch, f, graphs[i].x, graphs[i].edge_index, target=pred_of(graphs[i]))
                   for i in split_ids["TRAIN"])
        print(f"PGExplainer epoch {epoch}: loss {loss / len(split_ids['TRAIN']):.4f}", flush=True)
    for s, ids in split_ids.items():
        for i in ids:
            g = graphs[i]; pred = pred_of(g)
            save_explanation(out_path(upstream, "PGExplainer", s, g, pred), g, pg(g.x, g.edge_index, target=pred).edge_mask)
    log["pgexplainer_seconds"] = round(time.time() - t0, 1)

    # GNNExplainer: one optimisation per graph (resumable)
    t0 = time.time(); n = 0
    gx = Explainer(model=f, algorithm=GNNExplainer(**GNNEXPL_CONFIG), explanation_type="model",
                   edge_mask_type="object", model_config=MODEL_CONFIG)
    for s, ids in split_ids.items():
        for k, i in enumerate(ids):
            g = graphs[i]; pred = pred_of(g); path = out_path(upstream, "GNNExplainer", s, g, pred)
            if os.path.exists(path):
                continue
            torch.manual_seed(i)
            save_explanation(path, g, gx(g.x, g.edge_index).edge_mask); n += 1
            if n % 100 == 0:
                print(f"GNNExplainer {s} {k + 1}/{len(ids)} ({(time.time() - t0) / n:.2f}s/graph)", flush=True)
    log["gnnexplainer_seconds"] = round(time.time() - t0, 1)


def load_ba_splits(explainer, model, min_num_include=5):
    le, utils, T = glg._M["le"], glg._M["utils"], glg._M["T"]
    splits = {}
    for s in ["TRAIN", "VAL", "TEST"]:
        with contextlib.redirect_stdout(io.StringIO()):
            kw = dict(explainer=explainer, model=model, evaluate_method=False, remove_mix=False, min_num_include=min_num_include, split=s)
            adjs, _, ocls, bel, _, lec = le.read_bamultishapes(**kw)
            _, _, true_y, _, _, _ = glg._M["read_bamultishapes_true"](**kw)
        mk = lambda y: utils.LocalExplanationsDataset("", adjs, "same", transform=T.Compose([T.NormalizeFeatures()]),
                                                     y=lec, belonging=bel, task_y=y)
        splits[s] = dict(ds=mk(ocls), ds_true=mk(true_y), bel=bel, lec=np.array(lec))
    return splits


def cycle_precision(upstream, explainer, model, k=10):
    """Share of the k highest-weighted edges that lie on a cycle, averaged over TEST graphs.
    The BAMultiShapes background is a Barabasi-Albert tree, so cycle edges = motif edges.
    Random edges give the share of cycle edges (reported as the baseline)."""
    import networkx as nx
    from .own_f.data import load_bamultishapes
    graphs, split_ids = load_bamultishapes(upstream)
    prec, base, degenerate = [], [], 0
    for i in split_ids["TEST"]:
        g = graphs[i]
        files = glob.glob(os.path.join(upstream, "local_explanations", explainer, "BAMultiShapes", model, "TEST", "*", f"*_{i}.pkl"))
        W = np.load(files[0], allow_pickle=True)
        G = nx.Graph(); G.add_edges_from(g.edge_index.t().tolist())
        cyc = set()
        for c in nx.cycle_basis(G):
            for a, b in zip(c, c[1:] + c[:1]):
                cyc |= {(a, b), (b, a)}
        E = [(a, b) for a, b in g.edge_index.t().tolist() if a < b]
        w = np.array([W[a, b] for a, b in E])
        degenerate += int(np.allclose(w, w[0]))
        top = [E[j] for j in np.argsort(-w, kind="stable")[:k]]
        prec.append(np.mean([e in cyc for e in top])); base.append(np.mean([e in cyc for e in E]))
    return dict(precision_at_10=float(np.mean(prec)), random_baseline=float(np.mean(base)),
                graphs_with_constant_mask=int(degenerate), n_graphs=len(split_ids["TEST"]))


def stage_compare(upstream, seeds, out, log, e6_results):
    """Diagnostics for every explanation set; GLGExplainer only where the masks are informative.
    The authors' PGExplainer set is exactly E6 (BAMultiShapes), so its GLGExplainer results are reused."""
    names = glg._M["le"].bamultishapes_classes_names
    sets = {"PGExplainer (authors, original f)": ("PGExplainer", "GCN"),
            "PGExplainer (ours, our f)": ("PGExplainer", OUR_MODEL),
            "GNNExplainer (ours, our f)": ("GNNExplainer", OUR_MODEL)}
    hp = glg.load_config("BAMultiShapes")
    rows, diag = [], {}
    for name, (expl, model) in sets.items():
        d = cycle_precision(upstream, expl, model)
        if d["graphs_with_constant_mask"] == d["n_graphs"]:
            d["note"] = "all masks are constant (collapsed explainer): no informative local explanations, GLGExplainer not trained"
            diag[name] = d; print(name, d, flush=True)
            continue
        sp = load_ba_splits(expl, model)
        lec, bel = sp["TRAIN"]["lec"], sp["TRAIN"]["bel"]
        d.update(graphs_kept_train=len(set(bel)), explanations_train=int(len(lec)),
                 explanations_per_graph=round(len(lec) / max(len(set(bel)), 1), 2),
                 label_share_train={names[c]: round(float((lec == c).mean()), 3) for c in np.unique(lec)},
                 graphs_kept={s: len(set(sp[s]["bel"])) for s in sp})
        diag[name] = d; print(name, d, flush=True)
        if model == "GCN" and e6_results and os.path.exists(e6_results):
            for r in json.load(open(e6_results)):
                if r["experiment"] == "retrain_original" and r["seed"] in seeds:
                    rows.append(dict(explanations=name, seed=r["seed"], split=r["split"], len_fidelity=r["len_fidelity"],
                                     formula_fidelity=r["formula_fidelity"], accuracy=r["accuracy"], purity=r["purity"],
                                     purity_sd_clusters=r["purity_sd_clusters"], formulas=r["formulas"],
                                     epochs_run=r.get("epochs_run"), source="reused from E6"))
            continue
        for seed in seeds:
            ex, L, info = glg.train_one("BAMultiShapes", hp, sp, seed)
            LT = glg.make_loaders(sp, "ds_true")
            for s in ["TRAIN", "VAL", "TEST"]:
                m = glg.metrics(ex, L[s], LT[s])
                rows.append(dict(explanations=name, seed=seed, split=s, **{k: v for k, v in m.items() if k != "formulas"},
                                 formulas=" || ".join(m["formulas"]), epochs_run=info["epochs_run"]))
            t = rows[-1]
            print(f"  {name} seed {seed}: test fidelity {t['len_fidelity']:.3f}, accuracy {t['accuracy']:.3f}, purity {t['purity']:.3f}", flush=True)
    json.dump(rows, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=2)
    sdv = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    lines = ["# GLGExplainer with different local explainers (BAMultiShapes)", "",
             "Precision@10: share of the 10 highest-weighted edges on a cycle (= motif edges; the background is a tree), "
             "TEST graphs. GLGExplainer: test split, mean ± sample sd over seeds; fidelity vs the f that was explained.", "",
             "| Local explanations | Precision@10 | Graphs kept (train) | Fidelity | Accuracy | Purity |", "|---|---|---|---|---|---|"]
    base = None
    for name in sets:
        d = diag[name]; base = d["random_baseline"]
        te = [r for r in rows if r["explanations"] == name and r["split"] == "TEST"]
        if te:
            f_ = [r["len_fidelity"] for r in te]; a_ = [r["accuracy"] for r in te]; p_ = [r["purity"] for r in te]
            cells = f"{np.mean(f_):.2f} ± {sdv(f_):.2f} | {np.mean(a_):.2f} ± {sdv(a_):.2f} | {np.mean(p_):.2f} ± {sdv(p_):.2f}"
        else:
            cells = "– | – | –"
        kept = f"{d['graphs_kept_train']}/800" if "graphs_kept_train" in d else "–"
        lines.append(f"| {name} | {d['precision_at_10']:.2f} | {kept} | {cells} |")
    lines += ["", f"Random baseline for precision@10 (share of cycle edges): {base:.2f}", "", "Motif labels of the extracted subgraphs (train):", ""]
    for name, d in diag.items():
        lines.append(f"- {name}: {d.get('label_share_train', d.get('note'))}")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--f-weights", default="results/extension_datasets/f_bamultishapes.pt")
    ap.add_argument("--stage", choices=["explain", "compare", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--out", default="results/extension_datasets/local_explainers")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--e6-results", default="results/extension_datasets/BAMultiShapes/metrics.json",
                    help="E6 BAMultiShapes metrics, reused for the authors' PGExplainer set")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    # resolve all paths BEFORE glg.setup(), which changes the working directory to <upstream>/code
    upstream = os.path.abspath(a.upstream); out = os.path.abspath(a.out); fw = os.path.abspath(a.f_weights)
    e6 = os.path.abspath(a.e6_results)
    os.makedirs(out, exist_ok=True)
    log = dict(pg_config=PG_CONFIG, gnnexplainer_config=GNNEXPL_CONFIG, seeds=a.seeds)
    glg.setup(upstream)   # patches + cd into code/
    if a.stage in ["explain", "all"]:
        stage_explain(upstream, fw, log)
    if a.stage in ["compare", "all"]:
        stage_compare(upstream, a.seeds, out, log, e6)
    json.dump(log, open(os.path.join(out, "run_log.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

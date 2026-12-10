"""Helpers around the authors' original GLGExplainer code: data loading for all three datasets
(with f's predictions AND true labels), model construction, training and evaluation.

Call setup(upstream_dir) first: it applies the compatibility patches, changes into the
authors' code/ folder (their code uses relative paths) and imports their modules.
"""
import contextlib
import glob
import inspect
import io
import json
import os
import sys

import numpy as np
import torch

_M = {}   # imported upstream modules


def setup(upstream_dir):
    """Apply patches, cd into <upstream>/code and import the authors' modules."""
    from . import compat  # noqa: F401  (side effects: patches)
    code_dir = os.path.join(os.path.abspath(upstream_dir), "code")
    os.chdir(code_dir)
    sys.path.insert(0, code_dir)
    import local_explanations as le
    import models
    import utils
    import torch_geometric.transforms as T
    from torch_explain.logic.metrics import test_explanations
    from torch_explain.logic.nn import entropy
    _M.update(le=le, models=models, utils=utils, T=T, entropy=entropy, test_explanations=test_explanations)
    # Copies of the authors' readers that store the TRUE label (sub-folder name `c`) instead of f's
    # prediction. Only that one line changes, so thresholds, filtering and graph order are identical.
    for name in ["read_bamultishapes", "read_mutagenicity", "read_hin"]:
        src = inspect.getsource(getattr(le, name))
        assert src.count("ori_classes.append(gnn_pred)") == 1, name
        src = src.replace("ori_classes.append(gnn_pred)", "ori_classes.append(int(c))")
        src = src.replace(f"def {name}(", f"def {name}_true(")
        ns = {}
        exec(src, le.__dict__, ns)
        _M[name + "_true"] = ns[name + "_true"]
    os.makedirs("../trained_models/best_so_far", exist_ok=True)


CLASS_NAMES = lambda ds: {"BAMultiShapes": _M["le"].bamultishapes_classes_names,
                          "Mutagenicity": _M["le"].mutag_classes_names,
                          "HIN": _M["le"].priori_etn_classes_names}[ds]


def load_config(ds):
    with open(f"../config/{ds}_params.json") as f:
        hp = json.load(f)
    hp["log_models"] = True   # repo default False => early stopping keeps the LAST epoch, not the best
    return hp


def load_splits(ds, hp):
    """Local explanations exactly as in the authors' notebooks, with two target versions:
    ds = targets are f's predictions (training, fidelity); ds_true = true labels (accuracy only)."""
    le, utils, T = _M["le"], _M["utils"], _M["T"]
    splits = {}
    for s in ["TRAIN", "VAL", "TEST"]:
        with contextlib.redirect_stdout(io.StringIO()):
            if ds == "BAMultiShapes":
                kw = dict(evaluate_method=False, remove_mix=False, min_num_include=5, split=s)
                adjs, _, ocls, bel, _, lec = le.read_bamultishapes(**kw)
                _, _, true_y, bel_t, _, _ = _M["read_bamultishapes_true"](**kw)
                mk = lambda y: utils.LocalExplanationsDataset("", adjs, "same", transform=T.Compose([T.NormalizeFeatures()]),
                                                             y=lec, belonging=bel, task_y=y)
            else:
                if ds == "Mutagenicity":
                    kw = dict(evaluate_method=False, manual_cut=hp["manual_cut"], split=s)
                    adjs, _, _, ocls, bel, _, lec, emb = le.read_mutagenicity(**kw)
                    _, _, _, true_y, bel_t, _, _, _ = _M["read_mutagenicity_true"](**kw)
                else:
                    kw = dict(split=s, priori_annotation=True)
                    adjs, _, _, ocls, bel, _, lec, emb = le.read_hin(**kw)
                    _, _, _, true_y, bel_t, _, _, _ = _M["read_hin_true"](**kw)
                mk = lambda y: utils.LocalExplanationsDataset("", adjs, "embeddings", transform=None, y=lec, belonging=bel,
                                                             task_y=y, precomputed_embeddings=emb)
        assert list(bel) == list(bel_t)
        splits[s] = dict(ds=mk(ocls), ds_true=mk(true_y), bel=bel,
                         n_explanations=len(adjs), n_graphs=len(set(bel)),
                         gnn_accuracy=float(np.mean(np.array(ocls) == np.array(true_y))))
    return splits


def make_loaders(splits, which="ds"):
    utils = _M["utils"]
    return {s: utils.build_dataloader(d[which], d["bel"], num_input_graphs=128 if (s == "TRAIN" and which == "ds") else 256)
            for s, d in splits.items()}


def make_explainer(ds, hp, splits, seed):
    """NOTE: building the loaders resets the global RNG to 42 (authors' GroupBatchSampler),
    so the seed only affects the model initialisation, which happens before."""
    models = _M["models"]
    torch.manual_seed(seed)
    len_model = models.LEN(hp["num_prototypes"], hp["LEN_temperature"], remove_attention=hp["remove_attention"])
    kw = dict(num_features=hp["num_le_features"], activation=hp["activation"], num_hidden=hp["dim_prototypes"])
    if ds == "HIN":
        kw.update(backbone=hp["embedder_backbone"], num_layers=hp["embedder_num_layers"])
    le_model = models.LEEmbedder(**kw)
    L = make_loaders(splits)
    ex = models.GLGExplainer(len_model, le_model, "cpu", hyper_params=hp, classes_names=CLASS_NAMES(ds), dataset_name=ds,
                             num_classes=len(L["TRAIN"].dataset.data.task_y.unique()))
    return ex, L


def train_one(ds, hp, splits, seed):
    for f in glob.glob(f"../trained_models/best_so_far/best_so_far_{ds}_*"):
        os.remove(f)
    ex, L = make_explainer(ds, hp, splits, seed)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        ex.iterate(L["TRAIN"], L["VAL"], plot=False)
    log = buf.getvalue()
    best = [l for l in log.splitlines() if "Best epoch" in l]
    info = dict(epochs_run=len(ex.train_metrics), best_epoch_log=best[-1].strip() if best else None)
    return ex, L, info


@torch.no_grad()
def metrics(ex, loader, loader_true=None):
    """E-LEN fidelity, formula fidelity (both vs f's predictions), concept purity and, with
    loader_true, formula accuracy vs true labels (the paper's Accuracy)."""
    entropy, test_explanations, utils = _M["entropy"], _M["test_explanations"], _M["utils"]
    ex.eval()
    x, emb, ca, y1h, lec, idx, bel = ex.get_concept_vector(loader, return_raw=True)
    yp = ex.len_model(x).squeeze(-1)
    len_fid = float((y1h.eq(yp > 0).sum(1) == ex.num_classes).float().mean())
    ex.len_model.to("cpu"); x, y1h = x.cpu(), y1h.cpu(); m = torch.arange(x.shape[0]).long()
    exps = [entropy.explain_class(ex.len_model, x, y1h, train_mask=m, val_mask=m, target_class=c,
                                  max_accuracy=True, topk_explanations=3000, try_all=False)[0]
            for c in range(ex.num_classes)]
    formula_fid, _ = test_explanations(exps, x, y1h, mask=m, material=False)
    assign = ca.argmax(1).cpu().numpy()
    pur = utils.get_cluster_accuracy(assign, lec)
    out = dict(len_fidelity=len_fid, formula_fidelity=float(formula_fid),
               purity=float(np.mean(pur)), purity_sd_clusters=float(np.std(pur)),
               concepts_used=int(len(np.unique(assign))), formulas=[str(e) for e in exps])
    if loader_true is not None:
        xt, _, _, yt, _, _, _ = ex.get_concept_vector(loader_true, return_raw=True)
        acc, _ = test_explanations(exps, xt.cpu(), yt.cpu(), mask=torch.arange(xt.shape[0]).long(), material=False)
        out["accuracy"] = float(acc)
    return out

"""Load BAMultiShapes with the SAME train/val/test split and original-f predictions
used by the GLGExplainer repo (both are encoded in the local-explanation filenames:
local_explanations/PGExplainer/BAMultiShapes/GCN/<SPLIT>/<true_label>/<f_pred>_<graph_id>.pkl)."""
import os, pickle
import numpy as np
import torch
from torch_geometric.data import Data


def load_bamultishapes(repo_root):
    adjs, feats, labels = pickle.load(open(os.path.join(repo_root, "datasets/BAMultiShapes/BAMultiShapes.pkl"), "rb"))
    expl_dir = os.path.join(repo_root, "local_explanations/PGExplainer/BAMultiShapes/GCN")
    split_ids, orig_pred = {}, {}
    for split in ["TRAIN", "VAL", "TEST"]:
        split_ids[split] = []
        for c in ["0", "1"]:
            for fn in sorted(os.listdir(os.path.join(expl_dir, split, c))):
                pred, gid = map(int, fn.split(".")[0].split("_"))
                assert int(labels[gid]) == int(c)
                split_ids[split].append(gid)
                orig_pred[gid] = pred
    graphs = []
    for i in range(len(adjs)):
        A = np.array(adjs[i])
        ei = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long)
        graphs.append(Data(x=torch.tensor(np.array(feats[i]), dtype=torch.float), edge_index=ei,
                           y=torch.tensor([int(labels[i])]), graph_id=i,
                           orig_pred=torch.tensor([orig_pred.get(i, -1)])))
    return graphs, split_ids

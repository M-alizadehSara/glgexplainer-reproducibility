"""Compatibility patches for running the authors' original GLGExplainer code
(written for Python 3.7, PyTorch 1.10, PyG 2.0.3) with current library versions.

Import this module BEFORE importing the authors' modules. Nothing on disk is modified.
"""
import sys
import types

import networkx as nx
import numpy as np
import torch_geometric.transforms as T
from torch_geometric.utils import scatter as _pyg_scatter

# 1. Functions removed from networkx / numpy
nx.from_numpy_matrix = nx.from_numpy_array
nx.to_numpy_matrix = nx.to_numpy_array
np.Inf = np.inf
np.NaN = np.nan

# 2. torch_scatter (compiled extension, usually not installable) -> PyG's built-in scatter
_ts = types.ModuleType("torch_scatter")
_ts.scatter = lambda src, index, dim=0, out=None, dim_size=None, reduce="sum": \
    _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)
sys.modules["torch_scatter"] = _ts

# 3. wandb (the authors' experiment logger) -> no-op stub
_wb = types.ModuleType("wandb")


class _Dummy:
    def __init__(self, *a, **k):
        pass


for _name in ["Image", "Histogram", "Table", "Plotly"]:
    setattr(_wb, _name, _Dummy)
_wb.init = _wb.log = _wb.finish = _wb.watch = _wb.save = lambda *a, **k: None
sys.modules["wandb"] = _wb


# 4. PyG >= 2.4 NormalizeFeatures subtracts the minimum before normalising, which turns
#    constant node features (BAMultiShapes uses 0.1) into zeros. Restore the 2.0.3 behaviour:
#    divide each row by its sum, clamped to >= 1.
class OldNormalizeFeatures(T.BaseTransform):
    def forward(self, data):
        data.x = data.x / data.x.sum(-1, keepdim=True).clamp(min=1)
        return data


T.NormalizeFeatures = OldNormalizeFeatures

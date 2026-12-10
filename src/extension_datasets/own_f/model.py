"""
GNN f for BAMultiShapes: a PyTorch Geometric port of the graph-classification GCN
from the original PGExplainer code (flyingdoog/PGExplainer, codes/forgraph/models.py),
which is the model GLGExplainer's authors explained.

Differences from a "textbook" GCN (PyG GCNConv), all taken from the original code:
  * aggregation over the RAW adjacency: no self-loops, no degree normalisation
    (args.normadj=False, order 'AW': (A X) W + b)
  * each layer's node embeddings are L2-normalised (args.embnormlize=True), then ReLU
  * 3 layers, 20-20-20 hidden units; readout = mean pooling (paper, Appendix A.2.1)

forward(x, edge_index, batch=None, edge_weight=None) -> logits, so the model can be
wrapped directly by torch_geometric.explain.Explainer (edge masks enter as edge_weight).
"""
import torch
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool


class RawAdjConv(MessagePassing):
    """out_i = W( sum_{j in N(i)} w_ij * x_j ) + b   (raw adjacency, no self-loops).
    Implemented as a MessagePassing layer so that PyG explainers (GNNExplainer,
    PGExplainer, ...) can inject their edge masks into the messages."""
    def __init__(self, in_dim, out_dim):
        super().__init__(aggr="add")
        self.lin = torch.nn.Linear(in_dim, out_dim)
        torch.nn.init.xavier_normal_(self.lin.weight)
        torch.nn.init.zeros_(self.lin.bias)

    def forward(self, x, edge_index, edge_weight=None):
        return self.lin(self.propagate(edge_index, x=x, edge_weight=edge_weight))

    def message(self, x_j, edge_weight):
        return x_j if edge_weight is None else x_j * edge_weight.view(-1, 1)


class PGXGCN(torch.nn.Module):
    def __init__(self, in_dim=10, hidden=20, num_layers=3, num_classes=2, readout="mean"):
        super().__init__()
        dims = [in_dim] + [hidden] * num_layers
        self.convs = torch.nn.ModuleList([RawAdjConv(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.readout = readout
        self.out = torch.nn.Linear(2 * hidden if readout == "maxsum" else hidden, num_classes)

    def node_embeddings(self, x, edge_index, edge_weight=None):
        for conv in self.convs:
            x = conv(x, edge_index, edge_weight)
            x = F.normalize(x, p=2, dim=-1)
            x = F.relu(x)
        return x

    def forward(self, x, edge_index, batch=None, edge_weight=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = self.node_embeddings(x, edge_index, edge_weight)
        if self.readout == "maxsum":
            g = torch.cat([global_max_pool(h, batch), global_add_pool(h, batch)], dim=-1)
        else:
            g = global_mean_pool(h, batch)
        return self.out(g)

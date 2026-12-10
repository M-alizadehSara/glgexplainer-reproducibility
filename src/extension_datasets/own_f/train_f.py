"""Train our own f on BAMultiShapes and check agreement with the original f.
Usage (from the repository root): python -m src.extension_datasets.own_f.train_f --repo /path/to/gnn_logic_global_expl [--seed 0] [--epochs 5000] [--out f_bamultishapes.pt]
Setup matches the original PGExplainer config: Adam lr=1e-3, full-batch, no dropout/weight decay,
best epoch selected on validation accuracy (checked every 10 epochs)."""
import argparse, torch, torch.nn.functional as F
from torch_geometric.loader import DataLoader
from .model import PGXGCN
from .data import load_bamultishapes


def predict(model, graphs):
    model.eval()
    batch = next(iter(DataLoader(graphs, batch_size=len(graphs))))
    with torch.no_grad():
        return model(batch.x, batch.edge_index, batch.batch).argmax(1), batch.y, batch.orig_pred


def report(model, graphs, split_ids):
    rows = {}
    for s, ids in split_ids.items():
        p, y, o = predict(model, [graphs[i] for i in ids])
        rows[s] = dict(acc=(p == y).float().mean().item(), agreement=(p == o).float().mean().item())
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=5000); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--readout", default="mean"); ap.add_argument("--out", default="f_bamultishapes.pt")
    a = ap.parse_args()
    graphs, split_ids = load_bamultishapes(a.repo)
    torch.manual_seed(a.seed)
    model = PGXGCN(readout=a.readout)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    train = next(iter(DataLoader([graphs[i] for i in split_ids["TRAIN"]], batch_size=len(split_ids["TRAIN"]))))
    val = [graphs[i] for i in split_ids["VAL"]]
    best = (-1.0, None, 0)
    for ep in range(a.epochs):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(train.x, train.edge_index, train.batch), train.y).backward(); opt.step()
        if ep % 10 == 0:
            p, y, _ = predict(model, val); acc = (p == y).float().mean().item()
            if acc > best[0]:
                best = (acc, {k: v.clone() for k, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    torch.save(model.state_dict(), a.out)
    print(f"best epoch {best[2]}")
    for s, r in report(model, graphs, split_ids).items():
        print(f"{s:5}: accuracy {r['acc']:.3f} | agreement with original f {r['agreement']:.3f}")

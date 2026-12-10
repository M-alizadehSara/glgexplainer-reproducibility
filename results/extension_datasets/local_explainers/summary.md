# GLGExplainer with different local explainers (BAMultiShapes)

Precision@10: share of the 10 highest-weighted edges on a cycle (= motif edges; the background is a tree), TEST graphs. GLGExplainer: test split, mean ± sample sd over seeds; fidelity vs the f that was explained.

| Local explanations | Precision@10 | Graphs kept (train) | Fidelity | Accuracy | Purity |
|---|---|---|---|---|---|
| PGExplainer (authors, original f) | 0.64 | 800/800 | 0.92 ± 0.02 | 0.91 ± 0.02 | 0.70 ± 0.09 |
| PGExplainer (ours, our f) | 0.07 | – | – | – | – |
| GNNExplainer (ours, our f) | 0.33 | 800/800 | 0.98 ± 0.01 | 0.99 ± 0.01 | 0.73 ± 0.03 |

Random baseline for precision@10 (share of cycle edges): 0.24

Motif labels of the extracted subgraphs (train):

- PGExplainer (authors, original f): {'house': 0.125, 'grid': 0.167, 'wheel': 0.162, 'ba': 0.259, 'house+grid': 0.08, 'house+wheel': 0.105, 'wheel+grid': 0.075, 'all': 0.027}
- PGExplainer (ours, our f): all masks are constant (collapsed explainer): no informative local explanations, GLGExplainer not trained
- GNNExplainer (ours, our f): {'house': 0.046, 'grid': 0.052, 'wheel': 0.056, 'ba': 0.305, 'house+grid': 0.155, 'house+wheel': 0.169, 'wheel+grid': 0.17, 'all': 0.046}

AND-clauses in the extracted test formulas (clauses where >= 2 concepts must be present): PGExplainer (authors, original f): 11/41; GNNExplainer (ours, our f): 0/28.

GNNExplainer yields exactly one connected subgraph per graph (often containing two motifs), so each graph activates a single concept: the formulas reduce to lists of single concepts and lose the logical combination that is GLGExplainer's main idea.

PyG's PGExplainer collapsed on our f (all masks 0, constant loss) with every setting tried; see run_log.json.

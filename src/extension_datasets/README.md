# Workstream 2 — Generalizability (branch `extension-datasets`)

Question: do the BAMultiShapes findings hold on the paper's other datasets (Mutagenicity, HIN)?
Optional: does GLGExplainer depend on the local explainer (PGExplainer vs GNNExplainer)?

Unlike `src/experiment.py` (our portable re-implementation), these scripts run the **authors' original
code** (`gnn_logic_global_expl/code/`) with small compatibility patches, so they also serve as a
cross-check of the portable implementation.

## Files

| File | Purpose |
|---|---|
| `compat.py` | Patches for current library versions (see below) |
| `glg.py` | Data loading (f's predictions and true labels), training, metrics |
| `run_datasets.py` | Checkpoint evaluation + multi-seed retraining (E6) |
| `summarise.py` | Summary table and plots |
| `local_explainers.py` | Optional: PGExplainer vs GNNExplainer on our own GNN f |
| `own_f/` | Our re-trained GNN f for BAMultiShapes (model, data loader, training script) |

## Requirements

The full authors' repository (not only the BAMultiShapes files): `code/`, `config/`, `datasets/`,
`local_explanations/` and `trained_models/` for all three datasets.

```bash
pip install torch torch_geometric torch-explain networkx matplotlib scikit-learn
```

## Reproduce (from the repository root)

```bash
# E6: all three datasets, seeds 42-46 (~15 min on CPU, 2 threads)
python -m src.extension_datasets.run_datasets --upstream /path/to/gnn_logic_global_expl \
    --datasets BAMultiShapes Mutagenicity HIN --seeds 42 43 44 45 46 --out results/repeat_e6
python -m src.extension_datasets.summarise --results results/repeat_e6

# Optional: local explainers (writes explanation files into the upstream folder; GNNExplainer ~0.4 s/graph)
python -m src.extension_datasets.local_explainers --upstream /path/to/gnn_logic_global_expl \
    --f-weights results/extension_datasets/f_bamultishapes.pt --stage all \
    --e6-results results/repeat_e6/BAMultiShapes/metrics.json \
    --out results/repeat_e7
```

Do not run two experiments at the same time on the same machine: they compete for the CPU and
everything becomes much slower.

## Outputs (`results/extension_datasets/`)

- `<dataset>/metrics.json|csv` — every metric for every split, checkpoint and seed, including the extracted formulas
- `<dataset>/config_used.json` — hyperparameters, seeds, number of graphs/explanations, GNN accuracy
- `environment.json` — software versions, threads, runtime
- `summary.md|csv` — cross-dataset table; `cross_dataset.png|pdf`, `seed_spread.png|pdf` — figures
- `f_bamultishapes.pt` — weights of our GNN f (98% agreement with the original f)
- `local_explainers/` — optional extension results

## Main results (test split, seeds 42–46, Google Colab CPU)

| Dataset | Fidelity (paper → ours) | Accuracy (paper → ours) | Purity (paper → ours, mean over seeds) |
|---|---|---|---|
| BAMultiShapes | 0.96 → 0.93 ± 0.04 | 0.96 → 0.94 ± 0.04 | 0.87 → 0.73 ± 0.06 |
| Mutagenicity | 0.81 → 0.81 ± 0.01 | 0.79 → 0.79 ± 0.01 | 1.00 → 0.98 ± 0.01 |
| HIN | 0.85 → 0.86 ± 0.03 | 0.85 → 0.84 ± 0.02 | 0.78 → 0.60 ± 0.06 |

Fidelity and accuracy reproduce on all datasets; purity reproduces on Mutagenicity but not on HIN
(and in no seed on BAMultiShapes). Individual seeds change across environments (up to 0.07 in fidelity),
while checkpoint evaluations are identical. Details: `results/extension_datasets/summary.md`.
The local-explainer comparison (`local_explainers/`) was run in a single local environment.

Local explainers (BAMultiShapes): GNNExplainer finds motifs worse than PGExplainer (precision@10 0.33 vs 0.64)
but gives higher GLGExplainer fidelity (0.98 vs 0.92) in the archived comparison. It returns one subgraph per graph and the
formulas lose all multi-positive-concept clauses (0/28 vs 11/41 clauses). PyG's PGExplainer collapsed on our f. The supplied PGExplainer masks and new GNNExplainer masks explain different GNNs; this comparison is exploratory and cannot establish a causal effect of explainer choice. See the integrated report. Run E7 only with a disposable copy of the upstream repository.
Details: `results/extension_datasets/local_explainers/summary.md`.

## Settings and deviations from the authors' code

- Hyperparameters: the authors' `config/<dataset>_params.json`, unchanged except `log_models=True`
  (with the default `False`, early stopping keeps the last epoch instead of the best one).
- Seeds 42–46 (same as E4). The authors' `GroupBatchSampler` resets the global RNG to 42 when the data
  loaders are built, so the seed only changes the model initialisation.
- Metrics: *fidelity* = agreement of the E-LEN / extracted formulas with the GNN's predictions;
  *accuracy* = the same formulas vs the true labels (via copies of the authors' readers that store the
  true label instead of the GNN prediction; nothing else changes); *purity* = mean over concepts.
- Compatibility patches (`compat.py`): `nx.from_numpy_matrix` → `from_numpy_array`, `np.Inf` → `np.inf`,
  `torch_scatter` → PyG `scatter`, `wandb` stub, and the PyG 2.0.3 `NormalizeFeatures` behaviour
  (newer versions subtract the minimum and turn BAMultiShapes' constant features into zeros).
- Official E6 results: Google Colab (see `environment.json`). Also run locally (Python 3.13, PyTorch 2.15, PyG 2.8.1):
  same conclusions, different individual seeds.

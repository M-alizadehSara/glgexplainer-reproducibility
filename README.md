# GLGExplainer reproducibility study — three datasets

Graph Deep Learning, USI. Group project based on Azzolin et al., *Global Explainability of GNNs via Logic Combination of Learned Concepts*, ICLR 2023 ([paper](https://arxiv.org/abs/2210.07147), [authors' repository](https://github.com/steveazzolin/gnn_logic_global_expl)). We distinguish checkpoint recovery, training reproduction, and explanation quality across BAMultiShapes, Mutagenicity and HIN. The project uses original supplied masks/checkpoints and both portable and original-code implementations.

## Experiments and key findings

| ID | Experiment | Main result |
|---|---|---|
| E1 | Portable BAMultiShapes checkpoint | 98% test fidelity; 99% exact-rule accuracy; 87.86% concept purity |
| E2 | Constant feature sensitivity | Fidelity 49%, 98%, 39% at 0.0, 0.1, 0.2 |
| E3 | Threshold robustness | At 1.50: 100% fidelity on only 19/100 test graphs |
| E4 | Portable retraining, 5 seeds, 150 epochs | Fidelity 88.20 ± 6.18%; purity 70.29 ± 6.96% |
| E5 | Prototype count, 3 seeds per setting, 100 epochs | Eight prototypes have highest observed mean fidelity (88.33%) and purity (72.75%); descriptive only |
| E6 | Ann's original-code checkpoint and original-budget training | Three datasets; fidelity reproduces closely, HIN purity is lower |
| E6-C | Fixed-checkpoint audit and threshold sweep | 21 test conditions; all three default checkpoint scores independently recovered; coverage can collapse |
| E6-R | Corrected original-code training | 15 runs, complete retained-graph evaluation, best-loss checkpoints and held-out rules |
| E7 | Ann's exploratory alternative local explainer comparison | GNNExplainer 0.98 fidelity versus PGExplainer 0.92, but lower motif precision and fewer compositional clauses; different GNNs |
| E8 | Sara's training convergence and model selection | 22 trajectories; selected configuration 92.4% vs baseline 94.6% confirmation fidelity, training time reduced 16.49% |
| E9 | Raffi's rule interpretation and fine threshold sweep | 120 components, two disagreement cases, sharp coverage loss at 1.05 |
| E9-R | Semantic failure-case and stability audit | 18 checkpoint replays; corrected K=6 mean ARI 0.576 and aligned rule agreement 94.06% |
| E10-C | Threshold selected on validation (frozen E6-R models) | Max-val-fidelity always picks stricter thresholds and lowers test CAF; max-val-CAF raises test CAF 18.2→54.1% (Mutagenicity) and 46.5→72.0% (HIN) |
| E10-A | HIN, K=4, 20 seeds (42–61) | Test purity 64.2 ± 4.6% (55.4–72.4%); 0/20 seeds reach the published 78% (second environment: 62.1 ± 7.1%, max 77.8%) |
| E10-B | HIN prototype count chosen on validation (K=4/6/8, seeds 42–46) | Purity 64.8 → 68.2 → 79.1%, fidelity unchanged; validation selects K=8, matching the published 78% |

Corrected training (E6-R): means ± sample SD across seeds 42–46, test split. Coverage and CAF use the number of supplied original masks, not a claim about additional unavailable graphs.

| Dataset | Conditional fidelity (%) | Exact-rule accuracy (%) | Purity (%) | Coverage (%) | CAF (%) |
|---|---:|---:|---:|---:|---:|
| BAMultiShapes | 90.40 ± 3.58 | 90.60 ± 3.85 | 72.12 ± 5.57 | 100.00 | 90.40 |
| Mutagenicity | 80.41 ± 1.33 | 78.37 ± 1.33 | 97.52 ± 2.50 | 22.58 | 18.16 |
| HIN | 85.74 ± 1.17 | 85.04 ± 1.29 | 60.19 ± 4.67 | 54.25 | 46.51 |

Fidelity measures agreement with the fixed GNN on evaluated graphs; accuracy uses true labels. Purity is the mean modal-annotation fraction over occupied prototypes. Coverage is evaluated graphs / supplied masks; coverage-adjusted fidelity (CAF) is faithfully explained graphs / supplied masks. The historical E6 coverage estimates use retained counts, not independently recorded evaluated counts for every seed. The paper's purity refers to a validation-selected run, not the seed mean. For HIN, the E6-R validation-fidelity-selected seed 44 has 61.21% test purity; seed 46, selected by lowest validation loss across seeds, has 53.26%. The purity gap persists under both training protocols.

## Reproduce in Google Colab (recommended)

Obtain the trusted authors' repository folder `gnn_logic_global_expl-master`, containing original `code/`, `config/`, `local_explanations/`, and `trained_models/`. For E6/E7 local original-code runs also retain the full `datasets/` directory. Compress only the authors' folder into `gnn_logic_global_expl-master.zip`. Do not upload the course materials or this entire project. Only load trusted upstream data: the original readers use pickle-enabled NumPy loading. Do not redistribute upstream artifacts without permission.

1. Open `Run_GLGExplainer.ipynb` in [Colab](https://colab.research.google.com/) with a CPU runtime. Upload the authors' ZIP to `/content/gnn_logic_global_expl-master.zip` through the Files panel. Run the eight sections in order for E1–E5. Download `GLG_results.zip` before disconnecting.
2. Open `Run_Dataset_Refinement_Colab.ipynb` in a separate CPU runtime. Upload the same authors' ZIP. Run sections 1–4 for the checkpoint audit (E6-C), then sections 5–8 for all 15 corrected runs (E6-R) and download `GLG_refinement_results.zip`.
3. E6 and E7 use the original-code adapter. See [original workstream README](src/extension_datasets/README.md) for setup. The E7 command requires the full authors' repository, and writes generated masks into it; use a disposable copy.

4. For E8, open `Run_Training_Extension_Colab.ipynb` with CPU and the same authors' ZIP. Follow the seven steps; see [training documentation](src/extension_training/README.md).
5. For E9/E9-R, open `Run_Interpretability_Audit_Colab.ipynb` with CPU and the same authors' ZIP. The notebook contains the saved weights and reference CSVs needed for evaluation; no training is required. See [interpretability documentation](src/extension_interpretability/REFINEMENT.md). Raffi's original E9 notebook and results are included.

The E1–E5, E6-C/E6-R, and E8 notebooks were executed in Colab; E6/E7 have separate original-code instructions and saved outputs. E9-R was executed locally and replayed in Colab (Python 3.13.18, PyTorch 2.14.1+cpu). All eight numerical CSVs and four PNG figures match the local reference byte-for-byte, and all 18 recorded model SHA-256 hashes agree. The separate replay is archived in `results/extension_interpretability_repeat/`. For repeat runs, unpack outputs into a new directory rather than overwriting the committed evidence. A CPU runtime is sufficient. Package versions can change; log actual versions and do not expect identical independently trained weights across environments.

## Local execution (optional)

From the repository root, use a compatible Python environment. E1–E5 requirements pin the earlier portable CPU environment (Python 3.13.5 and torch 2.10.0; Colab used Python 3.13.18 and torch 2.14.1+cpu). For E6/E6-R install the extra dependencies in a separate environment. Colab E6-R used PyG 2.8.1, torch-explain 1.5.1, NumPy 2.4.6, NetworkX 3.7, torch 2.14.1+cu130 with explicit CPU execution. Refer to saved environment logs. The historical upstream environment is in the authors' `env.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Additional dependencies for the full unit-test suite and E9-R audit
python -m pip install pandas scipy scikit-learn
python src/extract_inputs.py "$HOME/Downloads/gnn_logic_global_expl-master.zip" --out upstream
python src/experiment.py --repo upstream --out results/repeat/reproduction
python src/experiment.py --repo upstream --out results/repeat/multiseed --train --epochs 150 --seeds 42 43 44 45 46 --prototypes 6
python src/experiment.py --repo upstream --out results/repeat/ablation --train --epochs 100 --seeds 42 43 44 --prototypes 2 4 6 8
python -m unittest discover -s src -p 'test_*.py' -v  # 18 tests
python src/plot_results.py --results results/repeat --report results/repeat/figures
```

The selective `upstream/` extraction above only contains BAMultiShapes inputs. For the following commands set `UPSTREAM` to the **full extracted** authors' folder (replace example path), not the selectively extracted folder. E6/E6-R/E7 depend on PyG and torch-explain. See [refinement protocol](src/extension_datasets/REFINEMENT.md) for details and limitations.

```bash
UPSTREAM="$HOME/Downloads/gnn_logic_global_expl-master"
python -m pip install -r src/extension_datasets/requirements_refinement.txt
python -m src.extension_datasets.run_datasets --upstream "$UPSTREAM" --datasets BAMultiShapes Mutagenicity HIN --seeds 42 43 44 45 46 --out results/repeat_e6
python -m src.extension_datasets.summarise --results results/repeat_e6
python -m src.extension_datasets.checkpoint_audit --upstream "$UPSTREAM" --out results/repeat_e6c
python -m src.extension_datasets.corrected_training --upstream "$UPSTREAM" --datasets BAMultiShapes Mutagenicity HIN --seeds 42 43 44 45 46 --out results/repeat_e6r
python -m src.extension_datasets.summarise_refinement --results results/repeat_e6c --corrected results/repeat_e6r
python -m unittest src.extension_datasets.test_refinement -v
```

Optional E7 (run only on a disposable full upstream copy, with all original dataset files available). The supplied GNN weights are **our retrained GNN**, not the authors' original GNN. The reference metrics are from E6; the archived E7 used a separate local execution, so exact archived E7 reference numbers may differ if using new E6 runs.

```bash
python -m src.extension_datasets.local_explainers --upstream "$UPSTREAM" --f-weights results/extension_datasets/f_bamultishapes.pt --e6-results results/repeat_e6/BAMultiShapes/metrics.json --stage all --out results/repeat_e7
```

### E10 (validation selection, 20 HIN seeds)

Colab: open `Run_E10_Colab.ipynb` (CPU, about 1 h). Locally:

```bash
python -m src.extension_datasets.val_threshold --upstream "$UPSTREAM" --out results/repeat_e10/threshold --corrected results/extension_refinement_corrected
python -m src.extension_datasets.corrected_training --upstream "$UPSTREAM" --out results/repeat_e10/runs --datasets HIN --threads 1 --seeds $(seq 42 61)
for K in 6 8; do python -m src.extension_datasets.corrected_training --upstream "$UPSTREAM" --out results/repeat_e10/runs --datasets HIN --threads 1 --num-prototypes $K --seeds 42 43 44 45 46; done
python -m src.extension_datasets.analyse_hin results/repeat_e10/runs --out results/repeat_e10/analysis
```

The primary E10 training runs (`results/extension_e10/runs/`, `analysis/`) were executed in one Colab session with `Run_E10_Colab.ipynb` (Python 3.13.18, PyTorch 2.14.1+cpu, PyG 2.8.1, torch-explain 1.5.1, one thread); the executed notebook is `Run_E10_Colab_executed.ipynb`. A complete second run of all 30 trainings in a different environment (PyTorch 2.15.0 CPU) is kept in `runs_env_torch2.15/` and `analysis_env_torch2.15/`. Trained weights change with the PyTorch build (e.g. HIN seed 42 restores epoch 321 in Colab, 195 under 2.15, 214 in E6-R), so compare E10 runs only within one environment. E10-C uses no training and gave byte-identical results in both environments. `--num-prototypes` and `--max-epochs` are optional; without them `corrected_training.py` behaves exactly as for E6-R (verified on HIN seed 42). E10-C reproduces all 15 saved E6-R test metrics at the default threshold.

## Saved evidence and report

| Directory or file | Contents |
|---|---|
| `results/colab/`, `results/reference/` | Primary and earlier E1–E5 raw outputs, plots and environment logs. Reference six-prototype ablation is in `ablation_k6/`. |
| `results/training_summary.csv` | E4/E5 per-environment summary |
| `results/extension_datasets/` | Ann's original E6/E7 outputs, configuration, plots, local-explainer diagnostics and retrained GNN weights |
| `results/extension_refinement/` | E6-C 21-condition audit, baseline comparison, per-prototype distributions, coverage estimates and figures |
| `results/extension_refinement_corrected/` | E6-R 15 saved `best.pt` checkpoints, histories, metrics, rules, cluster tables, representatives, summary and environment |
| `src/extension_datasets/` | Original adapter and additive audit/corrected trainer, tests and documentation |
| `results/extension_training/`, `results/extension_training_audit/` | E8 metrics, 44 checkpoints, convergence logs, selection lock and plots |
| `results/extension_interpretability/` | Raffi's E9 counts, rules, fine sweep and visualizations |
| `results/extension_interpretability_refined/` | E9-R stability, full-graph failure cases, fine threshold purity/CAF, E5 recovered weights and provenance |
| `src/extension_interpretability/` | Original notebook, audit, verification, unit tests and documentation |
| `results/extension_e10/` | E10-C validation threshold selection (`threshold/`), 30 Colab HIN training runs with checkpoints (`runs/`), seed and K summaries and figures (`analysis/`), and the second-environment replicate (`*_env_torch2.15/`) |
| `report/` | Integrated paper, LaTeX class, source figures and compiled PDF. Original extension fragments retained as provenance, not included twice. |

The original E1–E5 training `.pt` files were initially ignored during Git staging. The 12 E5 ablation checkpoints have now been recovered verbatim from the original Colab download under `results/extension_interpretability_refined/ablation_checkpoints/`; The five E4 weights have also been recovered verbatim from the original Colab download under `results/colab/multiseed/`. A fresh checkpoint evaluation reproduces all five saved test fidelity, accuracy and purity values; SHA-256 hashes and replay results are recorded in `results/colab/multiseed/checkpoint_recovery.json`. The CSV/JSON logs remain available. The 15 E6-R checkpoints are explicitly tracked. The original E6 weights are not included, so E6-R is a new protocol, not a repair of those exact weights.

To verify the committed corrected outputs without retraining and regenerate the report cluster figure:

```bash
python -m src.extension_datasets.report_audit
```

This checks the 15 run directories, minimum validation-loss epoch, rule error logs, per-seed metrics, summary and CAF, and regenerates `report/hin_clusters_comparison.pdf`. It checks saved artifacts, not model performance by rerunning inference.

Compile the integrated report locally (TeX Live) or upload the report sources and figures to Overleaf:

```bash
cd report
pdflatex -interaction=nonstopmode -halt-on-error report.tex
pdflatex -interaction=nonstopmode -halt-on-error report.tex
```

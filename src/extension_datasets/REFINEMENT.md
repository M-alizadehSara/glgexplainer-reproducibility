# E6 follow-up: cross-dataset explanation reliability

Authorship: original E6/E7 experiments and original-code adapter by Ann; this follow-up adds new modules and results alongside them. E6 is the original-code reproduction; E6-R is a distinct corrected training protocol. E6-C is the fixed-checkpoint threshold and concept audit. E6 and E6-R seeds are reported separately, not averaged together.

## Completed and verified

- Original readers on the supplied masks, thresholds scaled by 0.50, 0.75, 0.90, 1.00, 1.10, 1.25, 1.50. BAMultiShapes and HIN use a scaled per-graph elbow; Mutagenicity uses a scaled manual cut 0.37731856. All other filtering rules remain unchanged.
- Portable PyTorch GIN/GATv2 inference, including historical constant features and strict two-class LEN decisions. At 1.00, checkpoint fidelity, accuracy, purity, graph counts and component counts agree with Ann's original-code results on all datasets. See `checkpoint_validation.csv`.
- All retained components and graph IDs evaluated; fixed rules derived from the entire model Boolean truth table (2^K combinations), with no test labels used for extraction. This is an exact model-derived rule alternative, not the paper's heuristic entropy extraction. Rule agreement with LEN is by construction; fidelity to GNN is an empirical quantity.
- Coverage denominator: number of distinct original supplied masks in class directories, excluding feature files. Coverage-adjusted fidelity (CAF) = correctly mimicked covered graphs / supplied masks. Uncovered graphs are not scored as incorrect by conditional fidelity; CAF treats absence as failure to deliver a faithful explanation. Conditional metrics are undefined when coverage is zero.
- Per-prototype counts, unweighted occupied-cluster purity, annotated nearest assigned test subgraph. Molecular labels use the supplied dataset label mapping; diagrams are graph explanations, not complete molecules or bond-order diagrams. HIN labels are heuristic annotation categories, not ground truth.
- `ann_retained_coverage_all_splits.csv` combines independently counted raw mask files and Ann's saved configuration counts. `ann_coverage_adjusted.csv` is explicitly a derived estimate for her retrained runs; exact evaluated graph counts need a rerun. Checkpoint CAF is independently evaluated in the threshold CSVs.

## Run the completed audit

From project root, use the original supplied `gnn_logic_global_expl-master` folder (not the course archive). Trust the archive: original readers load pickled numpy files. CPU runtime.

```bash
python -m src.extension_datasets.checkpoint_audit --upstream /path/to/gnn_logic_global_expl-master --out results/extension_refinement_repeat
python -m src.extension_datasets.summarise_refinement --results results/extension_refinement_repeat
python -m unittest src.extension_datasets.test_refinement -v
```

Environment used for completed audit: torch 2.10.0+cpu, numpy 2.3.5, networkx 3.6.1, sympy 1.14.0, matplotlib 3.10.8. Run `pip install numpy networkx sympy matplotlib` if needed, using a working CPU torch install. No PyG or torch-explain required for E6-C. The optional `coverage_audit` module can recheck the original readers across all splits; it is slower than counting masks. The full all-split preprocessing audit timed out locally, but all 21 TEST model evaluations succeeded.

## E6-R: corrected training (completed in Colab)

The original code's sampler seeds global RNG during loader construction and skips singleton final batches. The original iterate loop only restores its saved best checkpoint on early stopping, not at the epoch limit. Our follow-up creates an independent grouped sampler retaining all components, seeds all initialization and group-order randomness, uses the upstream loss/optimizer/schedule and original dataset-specific epoch range and patience, saves the minimum validation-loss weights regardless of stopping reason, and does not run periodic formula inspection. This changes training beyond just checkpoint restoration, so any effect cannot be attributed to one fix alone.

```bash
python -m pip install -r src/extension_datasets/requirements_refinement.txt
python -m src.extension_datasets.corrected_training --upstream /path/to/gnn_logic_global_expl-master --datasets BAMultiShapes Mutagenicity HIN --seeds 42 43 44 45 46 --out results/repeat_e6r
python -m src.extension_datasets.summarise_refinement --results results/extension_refinement_repeat --corrected results/repeat_e6r
```

For each seed: save best.pt, history.csv, metrics.csv, rules.json, split cluster counts, representative test subgraphs; save all_metrics.csv and summary.csv. Train/validation heuristic rules use the torch-explain 1.5.1 API; any extraction or evaluation error is explicitly logged, with blank heuristic metrics rather than invented numbers. Exact truth-table rules are always computed independently. All 15 runs were completed in Colab. The exported results include the selected checkpoint, history, rules and per-split metrics for every seed; no heuristic extraction errors were logged. Independent checks of the saved results verified all minimum validation-loss epochs and the summary statistics. This is artifact verification, not an independent retraining. The standalone notebook reproduces this protocol. For exact repair of the three capped historical runs, original per-epoch checkpoints would be needed; these were not in the branch ZIP. The new runs are not a recovery of those exact historical weights.

## Interpretation and outstanding limitations

- All threshold sweeps are descriptive test sensitivity, not a test-based tuning procedure. If optimizing a threshold, select on VAL then test once. No additional dataset outside the paper is needed to establish this limitation.
- The original E7 compares different GNNs and the same-GNN PGExplainer attempt collapsed; it is treated as exploratory and does not support causal attribution to explainer choice. No new controlled E7 results claimed.
- The supplied HIN checkpoint and corrected retrained models show mixed annotation clusters. HIN E6-R mean test purity is 60.19% (sample SD 4.67 pp), with 85.74% mean fidelity. Seed 44 maximizes validation fidelity and has 61.21% test purity; seed 46 minimizes best validation loss across seeds and has 53.26% purity. Prototype indices are permutation-dependent across seeds. The mixing is descriptive, not a causal diagnosis.
- Reference Azzolin et al. (2023), ICLR, https://arxiv.org/abs/2210.07147; original implementation https://github.com/steveazzolin/gnn_logic_global_expl. Ann's branch is the primary record of E6/E7.

## Completed results and report audit

See `results/extension_refinement_corrected/summary.csv` and the integrated `report/report.tex`. The saved environment reports Python 3.13.16, torch 2.14.1+cu130, PyG 2.8.1 and torch-explain 1.5.1; the trainer uses CPU explicitly with two threads. To validate the committed artifacts and regenerate the HIN cluster comparison, run `python -m src.extension_datasets.report_audit` from the repository root. Original E6 and E6-R results are reported separately.

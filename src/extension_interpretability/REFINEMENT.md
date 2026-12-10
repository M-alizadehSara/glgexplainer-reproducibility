# E9 and E9-R — interpretability, semantic failure cases, and rule stability

Raffi's original E9 notebook (`Run_GLGExplainer_Interpretability.ipynb`), `results/extension_interpretability/` and `report/interpretability.tex` are kept as the E9 record. The original notebook embeds the same portable model as `src/experiment.py`. Its additional outputs use the supplied checkpoint and original PGExplainer masks, not new training. The refinements below are additive.

## Reproduce

Open `Run_Interpretability_Audit_Colab.ipynb` on CPU and upload only the **trusted** authors' `gnn_logic_global_expl-master.zip`. The notebook extracts the BAMultiShapes masks, full saved graphs, supplied checkpoint, and restores the embedded group checkpoint inputs and reference metrics. Run the five numbered sections and download `GLG_interpretability_results.zip`. No retraining or PyG is required. Treat the downloaded replay as a separate result set; do not overwrite the primary audit. The standalone notebook was executed in Colab. The exported replay in `results/extension_interpretability_repeat/` matches all eight reference CSVs and four PNG figures byte-for-byte, and the 18 recorded checkpoint SHA-256 hashes agree. The replay used Python 3.13.18 and PyTorch 2.14.1+cpu; the local reference used Python 3.13.5 and PyTorch 2.10.0+cpu.

For local execution, install `requirements.txt` plus `pandas scipy scikit-learn`, with a compatible PyTorch version, and extract the original repository into a separate directory. This audit additionally requires `datasets/BAMultiShapes/BAMultiShapes.pkl`, unlike the selective E1–E5 extraction. Only use trusted original data (pickle deserialization).

```bash
python -m unittest src.extension_interpretability.test_stability -v
python -m src.extension_interpretability.stability_audit --upstream /path/to/gnn_logic_global_expl-master --out results/repeat_e9r
python -m src.extension_interpretability.verify_artifacts --out results/repeat_e9r
```

## Results and method

- Reproduced all 16 fine threshold conditions and all 120 test component assignments/counts by motif, plus both exact Boolean rules (64 input combinations). No test graph activates P3 and P5 jointly. The grid–grid clause is a possible off-support inconsistency, not an observed error. The saved data labels agree with the exactly-two-detected-motif rule for all 100 test graphs; the supplied generator source uses an inverted numeric convention, so the saved data and matching mask directories are authoritative here.
- Graph 592: house + wheel in full graph, wheel retained, true and GNN class 1, explainer class 0. Graph 350: grid, true class 0, GNN class 1, explainer class 0. All 100 mask IDs/labels and mask support verified against saved full graphs. The figures highlight retained edges in the full graph. Motif detection uses induced subgraph isomorphism, not annotated edge-level ground truth.
- Replayed all five E6-R BAMultiShapes checkpoints and 12 E5 portable ablation checkpoints. The E5 checkpoint files are recovered verbatim from the team's original `GLG_results.zip` and added under `results/extension_interpretability_refined/ablation_checkpoints/`. Fidelity and purity match archived metrics for all 17 models. No E8 confirmation model is included in this stability experiment.
- Align equal-K prototypes between runs with maximum-overlap Hungarian matching on the same 970 TRAIN components, never on test assignments. Report permutation-invariant adjusted Rand index (ARI), aligned assignment accuracy on the 120 TEST components, agreement of strict two-output predictions on the same 100 TEST graphs, and exact truth-table agreement over all 2^K inputs after alignment. Cross-K comparisons are available for ARI and graph outputs only, not truth tables. Within-protocol pairs: 66 E5 (12 equal-K) and 10 E6-R (equal-K). Pairs share seeds and are descriptive, not independent observations. Uniform truth-table agreement includes many unobserved patterns and can be inflated by matching on unused inputs. Prototype alignments are not guaranteed semantic matches.
- Complexity counts DNF clauses, literals and clauses with at least two positive prototype literals, per class; exact truth-table simplification is distinct from the heuristic extraction in E6. More complex DNF does not necessarily imply more faithful semantic composition.

Primary outputs: `results/extension_interpretability_refined/` (CSV/PNG plus provenance with SHA-256 model hashes). Mean corrected six-prototype ARI = 0.576, output agreement = 0.844, aligned rule agreement = 0.941. E5 K=8 has mean class-1 DNF length 15.67 clauses versus 6.00 for K=6 and only 5.67 occupied prototypes on average. The study is descriptive, uses a single dataset and the same graph split, and does not establish causal effects of prototype count or training protocol. No new GNN or local explainer is trained.

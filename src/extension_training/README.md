# E8 — Training convergence, checkpoint policy and hyperparameter selection

This extension builds on E6-R (Ann's adapter plus corrected training); E8 results are stored separately from E6/E6-R. Reference: Azzolin et al. (2023), ICLR, https://arxiv.org/abs/2210.07147, https://github.com/steveazzolin/gnn_logic_global_expl. Original settings are read from the supplied BAMultiShapes config. E8.1–4 are completed; E8.2–4 were executed on Colab CPU.

## E8.1 — existing history audit
From repository root:

```bash
python -m src.extension_training.convergence --out results/repeat_e8_audit
```

The 15 E6-R histories yield mean executed epochs 393.0, 382.4 and 360.0 for BAMultiShapes, Mutagenicity and HIN. All BAMultiShapes runs stop before the original 2,000-epoch limit; two HIN runs reach the limit. On BAMultiShapes, mean validation fidelity at the best-loss checkpoint is 94.8%, versus retrospective peak 96.6% (+1.8 percentage points; 3/5 seeds have higher peaks). Historical peak checkpoints were not retained, so this is not evidence of test improvement. Training loss in the histories is an online epoch aggregate, not a frozen-model training score. Validation curves are shown separately per seed; dots mark minimum-loss epochs.

## E8.2–4 — prospective controlled training
Use original BAMultiShapes masks, six prototypes, architecture, other loss terms, CPU, original epoch range 1..1999, and original patience 100 based on validation loss. The E6-R grouped sampler and seed initialization are retained. Save two states per trajectory: minimum validation loss (ties earliest) and maximum validation fidelity (ties lower validation loss then earliest). Validation is evaluated without gradients. The two states share an identical training trajectory and stopping criterion.

Four prespecified configurations form a 2x2 screen:

| Config | LEN learning rate | R1 coefficient |
|---|---:|---:|
| baseline | 0.0005 | 0.09 |
| lr2 | 0.001 | 0.09 |
| r1half | 0.0005 | 0.045 |
| lr2_r1half | 0.001 | 0.045 |

R1 encourages each prototype to be close to at least one sample; reducing it may improve task fidelity or may harm concept purity. Doubling only LEN LR tests whether the reasoning head learns more quickly. No improvement is assumed.

Screen each config with seeds 42,43,44 (12 training trajectories, 24 validation records). Select the config+checkpoint policy by mean validation fidelity, ties prefer baseline, lr2, r1half, lr2_r1half in that order and loss before fidelity within a config. No test scores are computed during screening. `selection.json` records the locked choice and hash of the screen CSV. Confirm on fresh training seeds 47–51: baseline and selected hyperparameter config, with both checkpoint policies saved from each trajectory (5 or 10 new trajectories). Primary comparison is locked winner versus baseline/loss; report paired changes in strict fidelity, accuracy and concept purity, plus mean and sample SD. Also report descriptive within-config checkpoint-policy deltas. The test graph split is the same as E6-R; fresh seeds are not fresh test graphs. Do not reselect after seeing confirmation results. Screening is intentionally small; findings are exploratory and dataset-specific.

### Run in Colab
Open `Run_Training_Extension_Colab.ipynb`, select CPU and upload only the trusted original `gnn_logic_global_expl-master.zip`. Run numbered cells sequentially. The notebook embeds the existing E6-R adapter and new scripts. The original masks may contain pickle data: only use the course-provided trusted archive. All completed per-seed runs are retained and reused if a cell is repeated in the same environment. A changed software environment requires a new output directory rather than mixing runs. Download `GLG_training_results.zip` after completion, or the partial archive if interrupted.

### Run locally (from repository root)
Use an environment compatible with E6-R; install its dependency file plus pandas. Original inputs must be extracted to a separate upstream directory with code/config/local_explanations/trained_models. Example:

```bash
python -m pip install -r src/extension_datasets/requirements_refinement.txt pandas
python -m unittest src.extension_training.test_design -v
python -m src.extension_training.run_training --upstream /absolute/path/to/upstream --out results/repeat_e8 --stage screen
python -m src.extension_training.run_training --upstream /absolute/path/to/upstream --out results/repeat_e8 --stage confirm
python -m src.extension_training.summarise --out results/repeat_e8
```

The output includes both selected states, training history, configs, per-split metrics, environment, locked selection, confirmation summary, paired deltas and plot. E8 does not perform heuristic rule extraction (covered in E9); exact fixed-rule accuracy is verified from the model Boolean truth table. The verified Colab results are stored under `results/extension_training/`. Unit tests cover selection, ties, disjoint seeds and invalid test/incomplete screen rejection; training requires PyG/torch-explain and was executed in Colab, not independently rerun during the artifact audit. No causal claim is warranted if the chosen variant changes several factors together; screen records and paired policy comparisons remain available.

## Completed E8.2–4 results (Colab)

The validation-only screen selected `lr2/fidelity` (LEN LR 0.001, R1 0.09); the combined variant tied at 0.97 and lost by the predefined order.

| Config | Mean validation fidelity (loss) | Mean validation fidelity (fidelity) |
|---|---:|---:|
| baseline | 95.00% | 96.33% |
| lr2 | 95.33% | 97.00% |
| r1half | 93.33% | 95.00% |
| lr2_r1half | 95.67% | 97.00% |

Confirmation on seeds 47–51 (mean ± sample SD, percentage units):

| Config/policy | Test fidelity | Exact rule accuracy | Purity |
|---|---:|---:|---:|
| baseline/loss | 94.60 ± 4.51 | 94.80 ± 5.45 | 80.36 ± 6.94 |
| baseline/fidelity | 94.60 ± 4.51 | 94.80 ± 5.45 | 81.37 ± 6.81 |
| lr2/loss | 94.20 ± 4.21 | 94.80 ± 5.07 | 73.81 ± 1.88 |
| lr2/fidelity (locked) | 92.40 ± 5.59 | 93.00 ± 6.12 | 76.47 ± 2.68 |

The locked selection minus baseline/loss gives paired mean fidelity −2.20 pp (SD 3.49 pp; three ties, two decreases), accuracy −1.80 pp, and purity −3.89 pp. All test runs have 100% graph coverage. Within baseline, fidelity-based selection changes no test fidelity values; within lr2 it reduces mean test fidelity by 1.80 pp relative to loss-based selection. The higher LR reduces mean measured training time from 118.96 to 99.35 s (16.49%) and mean epochs from 376.6 to 312.6 (16.99%). All trajectories stop early. We retain the preselected comparison despite the negative outcome and do not reselect using the test scores. This small experiment does not establish universal superiority of either policy.

Artifact audit: ZIP CRC passed; all 22 completed trajectories, 44 checkpoint files and 84 metric records present; selected epochs checked against every saved history under the predefined tie rules; screen CSV SHA-256 matches the selection lock; aggregate and paired metrics independently recalculated. This audit verifies saved artifacts, not inference from the weights or independent retraining. The exported environment used CPU PyTorch 2.14.1, PyG 2.8.1 and torch-explain 1.5.1. The test graph split was reused from previous experiments, and the new seeds provide independent initializations, not a new dataset.

The report fragment `report/extension_training.tex` is included in the integrated `report/report.tex` and compiled `report/report.pdf`. The example commands above write to separate repeat directories, so the committed results are not overwritten.

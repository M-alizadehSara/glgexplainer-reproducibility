# Cross-dataset reproduction (authors' original code)

Test split. Fidelity and Accuracy: mean ± sample sd over seeds. Purity: mean ± sd over seeds; 'best-val' = run with the highest validation fidelity, ± across clusters (the paper's convention).

| Dataset | Source | Fidelity | Accuracy | Purity |
|---|---|---|---|---|
| BAMultiShapes | Paper | 0.96 ± 0.03 | 0.96 ± 0.03 | 0.87 ± 0.24 (best-val) |
| | Authors' checkpoint | 0.98 | 0.99 | 0.88 ± 0.24 |
| | Retrained, 5 seeds | 0.93 ± 0.04 | 0.94 ± 0.04 | 0.73 ± 0.06 (best-val: 0.81 ± 0.23) |
| Mutagenicity | Paper | 0.81 ± 0.01 | 0.79 ± 0.01 | 1.00 ± 0.00 (best-val) |
| | Authors' checkpoint | 0.83 | 0.81 | 0.93 ± 0.07 |
| | Retrained, 5 seeds | 0.81 ± 0.01 | 0.79 ± 0.01 | 0.98 ± 0.01 (best-val: 0.98 ± 0.02) |
| HIN | Paper | 0.85 ± 0.02 | 0.85 ± 0.02 | 0.78 ± 0.18 (best-val) |
| | Authors' checkpoint | 0.84 | 0.84 | 0.78 ± 0.18 |
| | Retrained, 5 seeds | 0.86 ± 0.03 | 0.84 ± 0.02 | 0.60 ± 0.06 (best-val: 0.61 ± 0.07) |

Per-seed details:

- **BAMultiShapes** (seeds 42,43,44,45,46): test fidelity [0.95, 0.88, 0.94, 0.98, 0.92], test purity [0.756, 0.704, 0.659, 0.812, 0.705], validation fidelity [0.96, 0.97, 0.93, 0.98, 0.94], epochs [382, 362, 525, 533, 307]; formula fidelity = E-LEN fidelity in all runs: True.
- **Mutagenicity** (seeds 42,43,44,45,46): test fidelity [0.796, 0.827, 0.816, 0.816, 0.816], test purity [0.993, 0.987, 0.963, 0.993, 0.981], validation fidelity [0.829, 0.829, 0.829, 0.829, 0.838], epochs [487, 499, 264, 259, 499]; formula fidelity = E-LEN fidelity in all runs: True.
- **HIN** (seeds 42,43,44,45,46): test fidelity [0.887, 0.826, 0.887, 0.835, 0.852], test purity [0.687, 0.599, 0.609, 0.53, 0.591], validation fidelity [0.89, 0.863, 0.904, 0.863, 0.877], epochs [275, 243, 292, 499, 365]; formula fidelity = E-LEN fidelity in all runs: True.

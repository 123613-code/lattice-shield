# Lattice Shield

Graph features for money-laundering detection.
Dataset: IBM AML HI-Small (Kaggle, synthetic), time-based 60/20/20 split.

| | PR-AUC | Precision | Recall | Alerts |
|---|---|---|---|---|
| Baseline | 0.100 | 18% | 25% | 2,466 |
| Baseline + graph | 0.463 | 54% | 44% | 1,485 |

Run: `python baseline.py` and `python graph_features.py` (place HI-Small_Trans.csv in the same folder).

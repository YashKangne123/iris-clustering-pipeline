# End-to-End Unsupervised Clustering & Data Audit Pipeline

A modular Python CLI pipeline (`main.py` + `src/`) for automated dataset auditing, preprocessing, standardization, and multi-algorithm clustering evaluation.

## Architecture
- `src/audit.py` — Automated missingness, duplicate, and distribution auditing.
- `src/cleaner.py` — Data rectification and cleaning pipeline.
- `src/clustering.py` — `StandardScaler` feature standardization, Elbow & Silhouette/Calinski-Harabasz search (`k = 2..8`), and benchmarking across **K-Means**, **Agglomerative Clustering**, and **DBSCAN**.
- `src/evaluate_viz.py` — Elbow/Silhouette curves, 2D PCA cluster projections, and cluster profile generation.

## Quick Start
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python main.py
```

## Author
**Yash Kangane** — PGCP-AI, C-DAC Kharghar | [GitHub](https://github.com/YashKangne123)

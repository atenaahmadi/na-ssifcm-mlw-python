# NA-SSIFCM-MLW in Python

[![tests](https://github.com/atenaahmadi/na-ssifcm-mlw-python/actions/workflows/tests.yml/badge.svg)](https://github.com/atenaahmadi/na-ssifcm-mlw-python/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

Neighborhood-aware semi-supervised intuitionistic fuzzy clustering with sample, feature and cluster weighting, plus an experimental extension: **Local Adaptive Feature Weighting (LAFW)**.

> This is an **unofficial** implementation, not affiliated with or endorsed by the paper's authors. Their official MATLAB code is at [Amin-Golzari-Oskouei/NA-SSIFCM-MLW](https://github.com/Amin-Golzari-Oskouei/NA-SSIFCM-MLW).

## Highlights

- Runs on a laptop CPU; depends only on NumPy, SciPy and scikit-learn.
- LAFW extension, switched on with `lafw=True`.
- Consensus ensemble over multiple initializations.
- Evaluation without hyper-parameter or seed selection on test labels, including simple baselines and an ablation.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
```

```python
from sklearn.datasets import load_wine
from na_ssifcm import NASSIFCM, minmax_scale, stratified_labeled_indices

data = load_wine()
X, y = minmax_scale(data.data), data.target
labeled = stratified_labeled_indices(y, rate=0.2, seed=42)

model = NASSIFCM(n_clusters=3, lafw=True).fit(X, y, labeled_idx=labeled)
model.labels_           # cluster of every sample
model.feature_weights_  # (clusters, features)
```

## LAFW

After the original feature-weight update, a second weight is computed from the inverse fuzzy within-cluster variance of every feature, and the two are blended:

$$v_{km} = \sum_n \tilde u_{nk}\,(x_{nm}-\mu_{km})^2, \qquad w^{LAFW}_{km} = \frac{1/v_{km}}{\sum_j 1/v_{kj}}, \qquad w_{km} = \lambda\, w_{km} + (1-\lambda)\, w^{LAFW}_{km}$$

where $\tilde u_{nk}$ is the membership normalized within cluster $k$ and $\lambda = 0.5$.

## Results

Accuracy (%) on the unlabeled 80%, mean ± standard deviation over 30 seeds, default parameters.

| Method | Iris | Wine | Breast Cancer |
|---|---:|---:|---:|
| K-Means (unsupervised) | 88.75 ± 1.09 | 94.93 ± 0.9 | 93.04 ± 0.43 |
| Nearest centroid | 91.86 ± 2.58 | 94.65 ± 1.53 | 93.98 ± 0.83 |
| 5-NN | 94.47 ± 2.12 | 94.3 ± 1.88 | 95.31 ± 0.51 |
| Logistic regression | 89.64 ± 2.56 | 96.53 ± 1.23 | 94.84 ± 0.79 |
| NA-SSIFCM-MLW | 96.42 ± 0.65 | 92.75 ± 0.75 | 94.76 ± 0.54 |
| NA-SSIFCM-MLW + LAFW | 95.86 ± 0.87 | 92.72 ± 0.82 | 94.4 ± 0.51 |
| NA-SSIFCM-MLW ensemble | 96.42 ± 0.65 | 92.75 ± 0.75 | 94.76 ± 0.54 |

![Benchmark](assets/benchmark.png)

### LAFW ablation

| Dataset | q | Without LAFW | With LAFW | Wins / losses (20 seeds) |
|---|---:|---:|---:|---:|
| Iris | -4 | 94.04 | 94.62 | 10 / 2 |
| Iris | 2 | 96.46 | 95.67 | 2 / 12 |
| Iris | 6 | 86.08 | 84.21 | 1 / 3 |
| Wine | -4 | 94.08 | 95.32 | 19 / 0 |
| Wine | 2 | 92.71 | 92.68 | 0 / 1 |
| Wine | 6 | 87.85 | 87.85 | 0 / 0 |
| Breast Cancer | -4 | 91.66 | 91.2 | 6 / 12 |
| Breast Cancer | 2 | 94.56 | 94.22 | 1 / 18 |
| Breast Cancer | 6 | 87.48 | 87.48 | 0 / 0 |

**Takeaways**

- LAFW is **not** a uniform improvement. It helps on Wine and Iris at `q = -4`, and slightly hurts or has no effect in most other settings tested.
- The ensemble gives the same accuracy as a single run: the labeled initialization already makes the model stable across seeds.
- The model is the best of the compared methods on Iris, but not on Wine or Breast Cancer.

## Reproduce

```bash
python experiments/benchmark.py
python experiments/ablation_lafw.py
python experiments/plot_results.py
```

## Differences from the paper

- Memberships of unlabeled samples start at random values, labeled ones at 0.99 for their class.
- Iteration stops when the cluster centers stop moving.
- The schedule of the cluster-weight exponent is simplified, with a one-step rollback when a cluster collapses.
- Feature weights are clipped to a small positive floor.
- Results here are not comparable with the paper's tables, which follow a different protocol.

## Limitations

Neighbor search builds a full pairwise distance tensor (memory grows with N² × features), so this is meant for small and medium datasets. Three small datasets are not enough for general claims.

## Citation

If you use this method, cite the original paper:

> A. Golzari Oskouei, N. Samadi, A. Bouyer, B. Arasteh. *A neighborhood-aware semi-supervised intuitionistic fuzzy clustering method with multi-level weighting.* Applied Soft Computing, 186, 114117, 2026.

## License

[MIT](LICENSE) © 2026 Atena Ahmadi

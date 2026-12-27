"""Preprocessing, label sampling and evaluation helpers."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def minmax_scale(X: np.ndarray) -> np.ndarray:
    """Scale every feature to [0, 1]; constant features become 0."""
    X = np.asarray(X, dtype=float)
    low, high = X.min(axis=0), X.max(axis=0)
    span = np.where(high - low < 1e-12, 1.0, high - low)
    return (X - low) / span


def stratified_labeled_indices(y: np.ndarray, rate: float, seed: int = 42) -> np.ndarray:
    """Pick `rate` of the samples of every class (at least one per class)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    labeled = []
    for cls in np.unique(y):
        members = np.where(y == cls)[0]
        size = max(1, int(round(rate * len(members))))
        labeled.extend(rng.choice(members, size=size, replace=False).tolist())
    return np.array(sorted(labeled), dtype=int)


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Accuracy under the best one-to-one mapping of clusters to classes."""
    _, true = np.unique(y_true, return_inverse=True)
    _, pred = np.unique(y_pred, return_inverse=True)
    size = max(true.max(), pred.max()) + 1
    table = np.zeros((size, size), dtype=int)
    np.add.at(table, (pred, true), 1)
    rows, cols = linear_sum_assignment(table, maximize=True)
    return table[rows, cols].sum() / len(true)

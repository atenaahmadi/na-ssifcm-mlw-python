"""Paired comparison with and without LAFW over several feature-weight exponents."""
import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine

from na_ssifcm import NASSIFCM, clustering_accuracy, minmax_scale, stratified_labeled_indices

SEEDS = range(20)


def main():
    rows = []
    for name, loader in {"Iris": load_iris, "Wine": load_wine, "Breast Cancer": load_breast_cancer}.items():
        data = loader()
        X, y = minmax_scale(data.data), data.target
        k = len(np.unique(y))
        for q in (-4, 2, 6):
            acc = {False: [], True: []}
            for seed in SEEDS:
                idx = stratified_labeled_indices(y, 0.2, seed)
                rest = np.setdiff1d(np.arange(len(y)), idx)
                for lafw in acc:
                    model = NASSIFCM(k, q=q, lafw=lafw, seed=seed).fit(X, y, labeled_idx=idx)
                    acc[lafw].append(100 * clustering_accuracy(y[rest], model.labels_[rest]))
            diff = np.array(acc[True]) - np.array(acc[False])
            rows.append({"dataset": name, "q": q,
                         "without_lafw": round(np.mean(acc[False]), 2),
                         "with_lafw": round(np.mean(acc[True]), 2),
                         "mean_diff": round(diff.mean(), 2),
                         "wins": int((diff > 0).sum()), "losses": int((diff < 0).sum())})
            print(rows[-1], flush=True)
    out = Path("results/ablation_lafw.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

"""Fixed-parameter benchmark: no hyper-parameter or seed selection on test labels.

Every method receives the same 20% labeled samples per seed and is scored only
on the remaining unlabeled samples.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid

from na_ssifcm import (NASSIFCM, ConsensusEnsemble, clustering_accuracy,
                       minmax_scale, stratified_labeled_indices)

DATASETS = {"Iris": load_iris, "Wine": load_wine, "Breast Cancer": load_breast_cancer}


def methods(k, seed):
    """Name -> function(X, y, labeled_idx) returning a label for every sample."""
    def supervised(estimator):
        return lambda X, y, idx: estimator.fit(X[idx], y[idx]).predict(X)

    def fuzzy(model):
        return lambda X, y, idx: model.fit(X, y, labeled_idx=idx).labels_

    return {
        "K-Means (unsupervised)": lambda X, y, idx: KMeans(k, n_init=10, random_state=seed).fit_predict(X),
        "Nearest centroid": supervised(NearestCentroid()),
        "5-NN": supervised(KNeighborsClassifier(5)),
        "Logistic regression": supervised(LogisticRegression(max_iter=5000)),
        "NA-SSIFCM-MLW": fuzzy(NASSIFCM(k, seed=seed)),
        "NA-SSIFCM-MLW + LAFW": fuzzy(NASSIFCM(k, seed=seed, lafw=True)),
        "NA-SSIFCM-MLW ensemble": fuzzy(ConsensusEnsemble(k, seed=seed)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--rate", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.csv"))
    args = parser.parse_args()

    rows = []
    for dataset, loader in DATASETS.items():
        data = loader()
        X, y = minmax_scale(data.data), data.target
        k = len(np.unique(y))
        scores = {}
        for seed in range(args.seeds):
            idx = stratified_labeled_indices(y, args.rate, seed)
            unlabeled = np.setdiff1d(np.arange(len(y)), idx)
            for name, run in methods(k, seed).items():
                pred = run(X, y, idx)
                scores.setdefault(name, []).append((
                    clustering_accuracy(y[unlabeled], pred[unlabeled]),
                    normalized_mutual_info_score(y[unlabeled], pred[unlabeled]),
                ))
        for name, values in scores.items():
            values = np.array(values)
            rows.append({
                "dataset": dataset, "method": name,
                "acc_mean": round(100 * values[:, 0].mean(), 2),
                "acc_std": round(100 * values[:, 0].std(), 2),
                "nmi_mean": round(values[:, 1].mean(), 4),
                "nmi_std": round(values[:, 1].std(), 4),
            })
            print(f"{dataset:14s} {name:25s} ACC {rows[-1]['acc_mean']:6.2f} ± {rows[-1]['acc_std']:5.2f}"
                  f"  NMI {rows[-1]['nmi_mean']:.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

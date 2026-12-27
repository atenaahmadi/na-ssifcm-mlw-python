"""Consensus clustering over several initializations (Fred & Jain, 2005)."""
import numpy as np
from sklearn.cluster import SpectralClustering

from .metrics import stratified_labeled_indices
from .model import NASSIFCM


class ConsensusEnsemble:
    """Run NASSIFCM several times and cluster the co-association matrix.

    All runs share the same labeled samples; only the initialization differs.
    Consensus cluster ids are arbitrary, so evaluate with ``clustering_accuracy``.
    """

    def __init__(self, n_clusters, n_runs=5, seed=42, **model_params):
        self.n_clusters, self.n_runs, self.seed = n_clusters, n_runs, seed
        self.model_params = model_params

    def fit(self, X, y, labeled_idx=None, supervision_rate=0.2):
        if labeled_idx is None:
            labeled_idx = stratified_labeled_indices(y, supervision_rate, self.seed)
        runs = np.array([
            NASSIFCM(self.n_clusters, seed=self.seed + 1000 * r, **self.model_params)
            .fit(X, y, labeled_idx=labeled_idx).labels_
            for r in range(self.n_runs)
        ])
        coassociation = (runs[:, :, None] == runs[:, None, :]).mean(axis=0)
        self.labels_ = SpectralClustering(
            n_clusters=self.n_clusters, affinity="precomputed", random_state=self.seed
        ).fit_predict(coassociation)
        return self

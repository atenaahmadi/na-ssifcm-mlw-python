"""NA-SSIFCM-MLW: neighborhood-aware semi-supervised intuitionistic fuzzy c-means
with sample, feature and cluster weighting, plus the optional LAFW extension.

Equation numbers in the comments refer to Golzari Oskouei et al.,
Applied Soft Computing 186 (2026) 114117.
"""
import numpy as np

from .metrics import stratified_labeled_indices

_TINY = 1e-12


def _kernel_distance(X: np.ndarray, centers: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Per-feature kernel distance, shape (N, K, M). Eq. 15."""
    return 1.0 - np.exp(-((X[:, None, :] - centers[None, :, :]) ** 2) * gamma)


def _local_dispersion_weights(X: np.ndarray, U: np.ndarray) -> np.ndarray:
    """LAFW: inverse fuzzy within-cluster variance of each feature, shape (K, M)."""
    weights = np.empty((U.shape[1], X.shape[1]))
    for k in range(U.shape[1]):
        u = U[:, k] / (U[:, k].sum() + _TINY)
        mean = np.sum(X * u[:, None], axis=0)
        var = np.maximum(np.sum(u[:, None] * (X - mean) ** 2, axis=0), _TINY)
        inverse = 1.0 / var
        weights[k] = inverse / (inverse.sum() + _TINY)
    return weights


class NASSIFCM:
    """Semi-supervised intuitionistic fuzzy clustering.

    Parameters
    ----------
    n_clusters : number of clusters (equal to the number of classes).
    alpha1, alpha2 : strength of the neighborhood and supervision terms.
    beta_if : intuitionistic fuzzy generator parameter (Eq. 19).
    q : feature-weight exponent.
    p_init, p_step, p_max : schedule of the cluster-weight exponent.
    n_neighbors : neighborhood size (Eq. 26).
    memory : momentum applied to feature and cluster weights.
    kernel_scale : numerator of the per-feature kernel width (Eq. 16).
    lafw : enable Local Adaptive Feature Weighting.
    lafw_blend : share of the original weights when LAFW is enabled.

    With ``beta_if=1`` (the default) the hesitation degree is zero.
    """

    def __init__(self, n_clusters, *, alpha1=1.0, alpha2=1.0, beta_if=1.0, q=2.0,
                 p_init=0.0, p_step=0.01, p_max=0.5, n_neighbors=5, memory=0.3,
                 kernel_scale=1.0, lafw=False, lafw_blend=0.5, max_iter=300,
                 tol=1e-7, seed=42):
        self.n_clusters = n_clusters
        self.alpha1, self.alpha2 = alpha1, alpha2
        self.beta_if = beta_if
        self.q = float(q)
        self.p_init, self.p_step, self.p_max = p_init, p_step, p_max
        self.n_neighbors = n_neighbors
        self.memory = memory
        self.kernel_scale = kernel_scale
        self.lafw, self.lafw_blend = lafw, lafw_blend
        self.max_iter, self.tol = max_iter, tol
        self.seed = seed

    def fit(self, X, y, labeled_idx=None, supervision_rate=0.2):
        """Fit the model.

        Only ``y[labeled_idx]`` is used. If ``labeled_idx`` is omitted, a
        stratified subset of size ``supervision_rate`` is drawn (this step
        needs the full ``y`` and is meant for benchmarking).
        """
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=float)
        N, M = X.shape
        K = self.n_clusters
        classes, y = np.unique(y, return_inverse=True)
        if labeled_idx is None:
            labeled_idx = stratified_labeled_indices(y, supervision_rate, self.seed)
        self.classes_, self.labeled_idx_ = classes, labeled_idx

        b = np.zeros(N)
        b[labeled_idx] = 1.0
        F = np.zeros((N, K))
        F[labeled_idx, y[labeled_idx]] = 1.0

        gamma = self.kernel_scale / np.maximum(X.var(axis=0), _TINY)  # Eq. 16

        C = np.empty((K, M))  # Eq. 18
        for k in range(K):
            members = np.where(F[:, k] == 1.0)[0]
            C[k] = X[members].mean(axis=0) if len(members) else X[rng.integers(0, N)]

        # Sample weights, Eq. 17
        affinity = np.exp(-((X[:, None, :] - C[None, :, :]) ** 2) * gamma)
        beta_n = np.sum(affinity * (1.0 - b[:, None] * F)[:, :, None], axis=(1, 2)) / K

        # Neighbors, Eq. 26
        dist = np.sum(1.0 - np.exp(-((X[:, None, :] - X[None, :, :]) ** 2) * gamma), axis=2)
        np.fill_diagonal(dist, np.inf)
        neighbors = np.argsort(dist, axis=1)[:, : self.n_neighbors]

        U = np.clip(rng.random((N, K)), _TINY, None)
        U /= U.sum(axis=1, keepdims=True)
        U[labeled_idx] = 0.01 / (K - 1)
        U[labeled_idx, y[labeled_idx]] = 0.99

        W = np.full((K, M), 1.0 / M)
        z = np.full(K, 1.0 / K)
        p = self.p_init

        for iteration in range(1, self.max_iter + 1):
            C_prev, U_prev, W_prev, z_prev, p_prev = C.copy(), U, W, z, p

            U = self._update_memberships(X, C, gamma, W, z, p, U, b, F, beta_n, neighbors)
            U_star = 1.0 - (1.0 - U ** self.beta_if) ** (1.0 / self.beta_if)  # Eq. 19
            term = (U ** 2 + U_star ** 2) + self.alpha2 * (U - b[:, None] * F) ** 2
            term = term * beta_n[:, None]

            C = self._update_centers(X, C_prev, gamma, term)
            D = _kernel_distance(X, C, gamma)
            W = self._update_feature_weights(X, D, term, U, W_prev)
            z = self._update_cluster_weights(D, term, W, z_prev, p)

            # Roll back and lower p if a cluster collapses
            if np.any(np.bincount(U.argmax(axis=1), minlength=K) <= 1):
                U, C, W, z = U_prev, C_prev, W_prev, z_prev
                p = max(self.p_init, p_prev - self.p_step)
            else:
                p = min(self.p_max, p_prev + self.p_step)

            if np.max(np.abs(C - C_prev)) < self.tol:
                break

        self.U_, self.U_star_ = U, 1.0 - (1.0 - U ** self.beta_if) ** (1.0 / self.beta_if)
        self.hesitation_ = self.U_star_ - U  # Eq. 20
        self.centers_, self.feature_weights_, self.cluster_weights_ = C, W, z
        self.sample_weights_, self.n_iter_ = beta_n, iteration
        self.labels_ = U.argmax(axis=1)
        return self

    def _update_memberships(self, X, C, gamma, W, z, p, U, b, F, beta_n, neighbors):
        """Eq. 22."""
        D = _kernel_distance(X, C, gamma)
        base = np.sum(D * (W ** self.q)[None] * (z ** p)[None, :, None], axis=2)
        base = np.maximum(base * beta_n[:, None], _TINY)
        penalty = np.sum((1.0 - U[neighbors]) ** 2, axis=1)
        total = (1.0 + self.alpha2) * base + (self.alpha1 / self.n_neighbors) * penalty
        total = np.maximum(total, _TINY)
        inverse_sum = np.sum(1.0 / total, axis=1)
        supervised = np.sum(F * base / total, axis=1)
        numer = (1.0
                 + (self.alpha2 * b)[:, None] * (F * base) * inverse_sum[:, None]
                 - (self.alpha2 * b * supervised)[:, None])
        U = numer / np.maximum(total * inverse_sum[:, None], _TINY)
        U = np.clip(U, _TINY, 1.0)
        return U / U.sum(axis=1, keepdims=True)

    def _update_centers(self, X, C_prev, gamma, term):
        """Eq. 23."""
        C = C_prev.copy()
        for k in range(len(C)):
            for m in range(X.shape[1]):
                w = term[:, k] * np.exp(-gamma[m] * (X[:, m] - C[k, m]) ** 2)
                total = w.sum()
                if total >= _TINY:
                    C[k, m] = np.sum(w * X[:, m]) / total
        return C

    def _update_feature_weights(self, X, D, term, U, W_prev):
        """Eq. 24 and 27-29, optionally blended with LAFW."""
        N, M = X.shape
        K = self.n_clusters
        dispersion = np.empty((K, M))
        for k in range(K):
            for m in range(M):
                dispersion[k, m] = np.sum(term[:, k] * D[:, k, m])
        dispersion = np.maximum(dispersion, _TINY)

        W = np.full((K, M), 1.0 / M)
        if abs(self.q - 1.0) >= _TINY:
            power = 1.0 / (self.q - 1.0)
            for k in range(K):
                ratios = (dispersion[k, :, None] / dispersion[k, None, :]) ** power
                W[k] = 1.0 / ratios.sum(axis=1)
        W[W <= 1.0 / np.sqrt(M * N)] = 0.0
        for k in range(K):
            total = W[k].sum()
            W[k] = W[k] / total if total >= _TINY else 1.0 / M

        if self.lafw:
            W = self.lafw_blend * W + (1.0 - self.lafw_blend) * _local_dispersion_weights(X, U)

        W = np.clip(self.memory * W_prev + (1.0 - self.memory) * W, 1e-8, None)
        return W / W.sum(axis=1, keepdims=True)

    def _update_cluster_weights(self, D, term, W, z_prev, p):
        """Eq. 25 and 30."""
        K = self.n_clusters
        wq = W ** self.q
        dispersion = np.empty(K)
        for k in range(K):
            dispersion[k] = np.sum(np.sum(wq[k][None, :] * D[:, k, :], axis=1) * term[:, k])
        dispersion = np.maximum(dispersion, _TINY)

        z = np.full(K, 1.0 / K)
        if abs(p - 1.0) >= _TINY:
            exponent = 1.0 / (p - 1.0)
            for k in range(K):
                z[k] = 1.0 / np.sum((dispersion[k] / dispersion) ** exponent)
        z = np.clip(z, _TINY, None)
        z /= z.sum()
        z = np.clip(self.memory * z_prev + (1.0 - self.memory) * z, _TINY, None)
        return z / z.sum()

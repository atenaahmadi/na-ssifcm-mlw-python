import numpy as np
import pytest
from sklearn.datasets import load_iris

from na_ssifcm import (NASSIFCM, ConsensusEnsemble, clustering_accuracy,
                       minmax_scale, stratified_labeled_indices)


@pytest.fixture(scope="module")
def iris():
    data = load_iris()
    return minmax_scale(data.data), data.target


@pytest.mark.parametrize("lafw", [False, True])
def test_outputs_are_valid_distributions(iris, lafw):
    X, y = iris
    model = NASSIFCM(3, lafw=lafw).fit(X, y)
    assert np.allclose(model.U_.sum(axis=1), 1)
    assert np.allclose(model.feature_weights_.sum(axis=1), 1)
    assert np.isclose(model.cluster_weights_.sum(), 1)
    assert clustering_accuracy(y, model.labels_) > 0.9


def test_unlabeled_targets_are_never_used(iris):
    X, y = iris
    idx = stratified_labeled_indices(y, 0.2, seed=0)
    scrambled = np.random.default_rng(0).permutation(y)
    scrambled[idx] = y[idx]
    first = NASSIFCM(3).fit(X, y, labeled_idx=idx)
    second = NASSIFCM(3).fit(X, scrambled, labeled_idx=idx)
    assert np.allclose(first.U_, second.U_)


def test_ensemble_runs(iris):
    X, y = iris
    model = ConsensusEnsemble(3, n_runs=3).fit(X, y)
    assert clustering_accuracy(y, model.labels_) > 0.9


def test_accuracy_ignores_cluster_ids():
    assert clustering_accuracy([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0

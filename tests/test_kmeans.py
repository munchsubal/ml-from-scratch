from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from ml.kmeans import KMeans
from tests.metrics import print_clustering_metrics


def test_kmeans_finds_cluster_structure() -> None:
    X, y = make_blobs(n_samples=600, centers=3, cluster_std=0.65, random_state=42)
    X = X.astype(float)
    y = y.astype(int)

    X_train = X[:420]
    y_train = y[:420]
    X_test = X[420:]
    y_test = y[420:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = KMeans(n_clusters=3, max_iter=100, tol=1e-6, random_state=42)

    fit_start = perf_counter()
    model.fit(X_train)
    fit_time_sec = perf_counter() - fit_start

    predict_start = perf_counter()
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
    predict_time_sec = perf_counter() - predict_start

    print_clustering_metrics(
        label="kmeans",
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        fit_time_sec=fit_time_sec,
        predict_time_sec=predict_time_sec,
    )

    assert train_predictions.shape == y_train.shape
    assert test_predictions.shape == y_test.shape
    assert model.cluster_centers_.shape == (3, X.shape[1])
    assert model.labels_.shape == y_train.shape
    assert model.inertia_ is not None and model.inertia_ > 0.0
    assert model.n_iter_ is not None and model.n_iter_ <= 100
    assert adjusted_rand_score(y_test, test_predictions) > 0.9


def test_kmeans_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        KMeans(n_clusters=0)

    with pytest.raises(ValueError):
        KMeans(max_iter=0)

    with pytest.raises(ValueError):
        KMeans(tol=0.0)


def test_kmeans_rejects_invalid_shapes() -> None:
    model = KMeans(n_clusters=2)

    with pytest.raises(ValueError):
        model.fit(np.array([1.0, 2.0, 3.0]))

    with pytest.raises(ValueError):
        KMeans(n_clusters=3).fit(np.array([[1.0], [2.0]]))

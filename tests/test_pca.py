from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler

from ml.pca import PCA
from tests.metrics import print_pca_metrics


def test_pca_captures_correlated_structure() -> None:
    X, _ = make_regression(
        n_samples=500,
        n_features=5,
        n_informative=3,
        noise=8.0,
        effective_rank=2,
        tail_strength=0.2,
        random_state=42,
    )
    X = X.astype(float)

    X_train = X[:350]
    X_test = X[350:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = PCA(n_components=2)

    fit_start = perf_counter()
    train_transformed = model.fit_transform(X_train)
    fit_time_sec = perf_counter() - fit_start

    predict_start = perf_counter()
    test_transformed = model.transform(X_test)
    predict_time_sec = perf_counter() - predict_start

    print_pca_metrics(
        label="pca",
        model=model,
        X_train=X_train,
        X_test=X_test,
        fit_time_sec=fit_time_sec,
        predict_time_sec=predict_time_sec,
    )

    reconstructed_train = model.inverse_transform(train_transformed)
    reconstructed_test = model.inverse_transform(test_transformed)

    train_reconstruction_mse = float(np.mean((X_train - reconstructed_train) ** 2))
    test_reconstruction_mse = float(np.mean((X_test - reconstructed_test) ** 2))

    assert train_transformed.shape == (350, 2)
    assert test_transformed.shape == (150, 2)
    assert model.components_.shape == (2, X.shape[1])
    assert model.mean_.shape == (X.shape[1],)
    assert model.explained_variance_ratio_.sum() > 0.7
    assert train_reconstruction_mse < 0.3
    assert test_reconstruction_mse < 0.35
    assert np.allclose(model.components_ @ model.components_.T, np.eye(2), atol=1e-6)


def test_pca_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        PCA(n_components=0)

    with pytest.raises(ValueError):
        PCA(n_components=-1)

    with pytest.raises(ValueError):
        PCA(n_components=5).fit(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_pca_rejects_invalid_shapes() -> None:
    model = PCA(n_components=1)

    with pytest.raises(ValueError):
        model.fit(np.array([1.0, 2.0, 3.0]))

    model.fit(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    with pytest.raises(ValueError):
        model.transform(np.array([1.0, 2.0]))
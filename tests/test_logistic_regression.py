from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

from ml.logistic_regression import LogisticRegression
from tests.metrics import print_classification_metrics


def _make_linearly_separable_dataset() -> tuple[np.ndarray, np.ndarray]:
    X, y = make_classification(
        n_samples=800,
        n_features=8,
        n_informative=6,
        n_redundant=1,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=1,
        class_sep=1.8,
        flip_y=0.03,
        random_state=42,
    )
    return X.astype(float), y.astype(int)


def test_logistic_regression_learns_simple_boundary() -> None:
    X, y = _make_linearly_separable_dataset()

    X_train = X[:560]
    y_train = y[:560]
    X_test = X[560:]
    y_test = y[560:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(learning_rate=0.2, max_iter=5000, tolerance=1e-10)

    fit_start = perf_counter()
    model.fit(X_train, y_train)
    fit_time_sec = perf_counter() - fit_start

    predict_start = perf_counter()
    predicted_labels = model.predict(X_test)
    predict_time_sec = perf_counter() - predict_start

    print_classification_metrics(
        label="logistic_regression",
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        fit_time_sec=fit_time_sec,
        predict_time_sec=predict_time_sec,
    )

    probabilities = model.predict_proba(X_test)

    assert model.loss_history_
    assert model.loss_history_[0] > model.loss_history_[-1]
    assert model.score(X_test, y_test) > 0.8
    assert predicted_labels.shape == y_test.shape
    assert probabilities.shape == (X_test.shape[0], 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_logistic_regression_requires_binary_labels() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 2])

    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.fit(X, y)


def test_logistic_regression_rejects_invalid_shapes() -> None:
    model = LogisticRegression()
    with pytest.raises(ValueError):
        model.fit(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]))
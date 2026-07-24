from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest

from ml.logistic_regression import LogisticRegression
from tests.metrics import print_classification_metrics


def _make_linearly_separable_dataset() -> tuple[np.ndarray, np.ndarray]:
    X = np.array(
        [
            [-2.0, -1.0],
            [-1.5, -0.5],
            [-1.0, -1.5],
            [-0.5, -1.0],
            [1.0, 1.2],
            [1.5, 0.8],
            [2.0, 1.5],
            [2.5, 2.0],
        ]
    )
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    return X, y


def test_logistic_regression_learns_simple_boundary() -> None:
    X, y = _make_linearly_separable_dataset()

    model = LogisticRegression(learning_rate=0.2, max_iter=5000, tolerance=1e-10)

    fit_start = perf_counter()
    model.fit(X, y)
    fit_time_sec = perf_counter() - fit_start

    predict_start = perf_counter()
    predicted_labels = model.predict(X)
    predict_time_sec = perf_counter() - predict_start

    print_classification_metrics(
        label="logistic_regression",
        model=model,
        X=X,
        y=y,
        fit_time_sec=fit_time_sec,
        predict_time_sec=predict_time_sec,
    )

    probabilities = model.predict_proba(X)

    assert model.loss_history_
    assert model.loss_history_[0] > model.loss_history_[-1]
    assert model.score(X, y) == pytest.approx(1.0, abs=1e-10)
    assert np.array_equal(predicted_labels, y)
    assert probabilities.shape == (X.shape[0], 2)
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
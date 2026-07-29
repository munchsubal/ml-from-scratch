from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest
from sklearn.datasets import make_moons

from ml.knn import KNNClassifier
from tests.metrics import print_classification_metrics


def test_knn_predicts_expected_labels_and_prints_metrics() -> None:
    X, y = make_moons(n_samples=400, noise=0.28, random_state=42)
    X = X.astype(float)
    y = y.astype(int)

    X_train = X[:280]
    y_train = y[:280]
    X_test = X[280:]
    y_test = y[280:]

    X_eval = X_test[:40]
    y_eval = y_test[:40]

    model = KNNClassifier(n_neighbors=7)

    fit_start = perf_counter()
    model.fit(X_train, y_train)
    fit_time_sec = perf_counter() - fit_start

    predict_start = perf_counter()
    y_pred = model.predict(X_eval)
    predict_time_sec = perf_counter() - predict_start

    print_classification_metrics(
        label="knn_classifier",
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_eval,
        y_test=y_eval,
        fit_time_sec=fit_time_sec,
        predict_time_sec=predict_time_sec,
    )

    assert y_pred.shape == y_eval.shape
    assert model.score(X_eval, y_eval) > 0.75
    assert model.score(X_test, y_test) > 0.8


def test_knn_tie_break_is_deterministic() -> None:
    X_train = np.array(
        [
            [0.0, 0.0],
            [0.0, 2.0],
            [2.0, 0.0],
            [2.0, 2.0],
        ]
    )
    y_train = np.array([0, 1, 1, 0])

    model = KNNClassifier(n_neighbors=4)
    model.fit(X_train, y_train)

    # All points are equidistant from (1, 1), so we get a 2-vs-2 tie.
    # Deterministic rule picks the smallest class label.
    prediction = model.predict(np.array([[1.0, 1.0]]))
    assert prediction[0] == 0


def test_knn_rejects_invalid_shapes() -> None:
    model = KNNClassifier(n_neighbors=3)

    with pytest.raises(ValueError):
        model.fit(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]))


def test_knn_rejects_too_many_neighbors() -> None:
    X_train = np.array([[0.0], [1.0], [2.0]])
    y_train = np.array([0, 1, 1])
    model = KNNClassifier(n_neighbors=4)

    with pytest.raises(ValueError):
        model.fit(X_train, y_train)
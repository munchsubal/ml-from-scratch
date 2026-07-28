from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest
from sklearn.datasets import make_moons

from ml.decision_tree import DecisionTreeClassifier
from tests.metrics import print_classification_metrics


def test_decision_tree_learns_simple_threshold_split() -> None:
    X, y = make_moons(n_samples=400, noise=0.25, random_state=42)
    X = X.astype(float)
    y = y.astype(int)

    X_train = X[:280]
    y_train = y[:280]
    X_test = X[280:]
    y_test = y[280:]

    model = DecisionTreeClassifier(max_depth=4, min_samples_split=4, min_samples_leaf=3)

    fit_start = perf_counter()
    model.fit(X_train, y_train)
    fit_time_sec = perf_counter() - fit_start

    predict_start = perf_counter()
    predictions = model.predict(X_test)
    predict_time_sec = perf_counter() - predict_start

    print_classification_metrics(
        label="decision_tree",
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        fit_time_sec=fit_time_sec,
        predict_time_sec=predict_time_sec,
    )

    assert predictions.shape == y_test.shape
    assert model.score(X_test, y_test) > 0.8
    assert model.root_ is not None
    assert model.root_.feature_index in {0, 1}
    assert model.root_.threshold is not None
    assert model.root_.left is not None
    assert model.root_.right is not None


def test_decision_tree_respects_max_depth() -> None:
    X = np.array(
        [
            [1.0],
            [2.0],
            [3.0],
            [4.0],
        ]
    )
    y = np.array([0, 0, 1, 1])

    model = DecisionTreeClassifier(max_depth=0)
    model.fit(X, y)

    assert model.root_ is not None
    assert model.root_.is_leaf
    assert model.root_.prediction == 0


def test_decision_tree_rejects_invalid_shapes() -> None:
    model = DecisionTreeClassifier()
    with pytest.raises(ValueError):
        model.fit(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]))


def test_decision_tree_rejects_invalid_max_depth() -> None:
    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_depth=-1)
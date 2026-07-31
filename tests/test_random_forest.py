from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

from ml.random_forest import RandomForestClassifier
from tests.metrics import print_classification_metrics


def test_random_forest_learns_non_linear_boundary() -> None:
    X, y = make_moons(n_samples=600, noise=0.25, random_state=42)
    X = X.astype(float)
    y = y.astype(int)

    X_train = X[:420]
    y_train = y[:420]
    X_test = X[420:]
    y_test = y[420:]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=25,
        max_depth=5,
        max_features="sqrt",
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
    )

    fit_start = perf_counter()
    model.fit(X_train, y_train)
    fit_time_sec = perf_counter() - fit_start

    predict_start = perf_counter()
    predictions = model.predict(X_test)
    predict_time_sec = perf_counter() - predict_start

    print_classification_metrics(
        label="random_forest",
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        fit_time_sec=fit_time_sec,
        predict_time_sec=predict_time_sec,
    )

    assert predictions.shape == y_test.shape
    assert model.score(X_test, y_test) > 0.85
    assert len(model.estimators_) == 25
    assert len(model.feature_indices_) == 25
    assert all(tree.root_ is not None for tree in model.estimators_)


def test_random_forest_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        RandomForestClassifier(n_estimators=0)

    with pytest.raises(ValueError):
        RandomForestClassifier(max_features=0)


def test_random_forest_rejects_invalid_shapes() -> None:
    model = RandomForestClassifier(n_estimators=3)
    with pytest.raises(ValueError):
        model.fit(np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]))

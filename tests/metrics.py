"""Helpers for printing evaluation metrics in tests only.

These helpers keep reporting logic out of the library code while still making
it easy to print consistent timing and quality metrics during pytest runs.
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import adjusted_rand_score


def time_call(function: Callable[[], object]) -> tuple[object, float]:
    """Run a callable and return its result together with elapsed seconds."""

    start = perf_counter()
    result = function()
    elapsed = perf_counter() - start
    return result, elapsed


def print_regression_metrics(
    *,
    label: str,
    model: object,
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_test: ArrayLike,
    y_test: ArrayLike,
    fit_time_sec: float,
    predict_time_sec: float,
) -> None:
    """Print train/test metrics for a fitted regression model."""

    X_train_array = np.asarray(X_train, dtype=float)
    y_train_array = np.asarray(y_train, dtype=float)
    X_test_array = np.asarray(X_test, dtype=float)
    y_test_array = np.asarray(y_test, dtype=float)

    train_predictions = np.asarray(model.predict(X_train_array), dtype=float)
    test_predictions = np.asarray(model.predict(X_test_array), dtype=float)

    train_mse = float(np.mean((y_train_array - train_predictions) ** 2))
    test_mse = float(np.mean((y_test_array - test_predictions) ** 2))
    train_r2 = float(model.score(X_train_array, y_train_array))
    test_r2 = float(model.score(X_test_array, y_test_array))
    loss_history = getattr(model, "loss_history_", [])
    final_loss = float(loss_history[-1]) if loss_history else float("nan")
    iterations = getattr(model, "n_iter_", None)

    print(f"[{label}] fit_time_sec={fit_time_sec:.6f}")
    print(f"[{label}] predict_time_sec={predict_time_sec:.6f}")
    print(f"[{label}] train_r2={train_r2:.6f}")
    print(f"[{label}] test_r2={test_r2:.6f}")
    print(f"[{label}] train_mse={train_mse:.6f}")
    print(f"[{label}] test_mse={test_mse:.6f}")
    print(f"[{label}] final_objective={final_loss:.6f}")
    print(f"[{label}] iterations={iterations}")


def print_classification_metrics(
    *,
    label: str,
    model: object,
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_test: ArrayLike,
    y_test: ArrayLike,
    fit_time_sec: float,
    predict_time_sec: float,
) -> None:
    """Print train/test metrics for a fitted classification model."""

    X_train_array = np.asarray(X_train, dtype=float)
    y_train_array = np.asarray(y_train)
    X_test_array = np.asarray(X_test, dtype=float)
    y_test_array = np.asarray(y_test)

    train_predictions = np.asarray(model.predict(X_train_array))
    test_predictions = np.asarray(model.predict(X_test_array))

    train_accuracy = float(np.mean(train_predictions == y_train_array))
    test_accuracy = float(np.mean(test_predictions == y_test_array))
    loss_history = getattr(model, "loss_history_", [])
    final_loss = float(loss_history[-1]) if loss_history else None
    iterations = getattr(model, "n_iter_", None)

    print(f"[{label}] fit_time_sec={fit_time_sec:.6f}")
    print(f"[{label}] predict_time_sec={predict_time_sec:.6f}")
    print(f"[{label}] train_accuracy={train_accuracy:.6f}")
    print(f"[{label}] test_accuracy={test_accuracy:.6f}")
    if final_loss is None:
        print(f"[{label}] final_loss=n/a")
    else:
        print(f"[{label}] final_loss={final_loss:.6f}")
    print(f"[{label}] iterations={iterations}")


def print_clustering_metrics(
    *,
    label: str,
    model: object,
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_test: ArrayLike,
    y_test: ArrayLike,
    fit_time_sec: float,
    predict_time_sec: float,
) -> None:
    """Print train/test metrics for a fitted clustering model."""

    X_train_array = np.asarray(X_train, dtype=float)
    y_train_array = np.asarray(y_train)
    X_test_array = np.asarray(X_test, dtype=float)
    y_test_array = np.asarray(y_test)

    train_predictions = np.asarray(model.predict(X_train_array))
    test_predictions = np.asarray(model.predict(X_test_array))

    train_ari = float(adjusted_rand_score(y_train_array, train_predictions))
    test_ari = float(adjusted_rand_score(y_test_array, test_predictions))

    train_inertia = float(getattr(model, "inertia_", float("nan")))
    test_distances = np.asarray(model.transform(X_test_array), dtype=float)
    test_inertia = float(np.sum(np.min(test_distances ** 2, axis=1)))
    iterations = getattr(model, "n_iter_", None)

    print(f"[{label}] fit_time_sec={fit_time_sec:.6f}")
    print(f"[{label}] predict_time_sec={predict_time_sec:.6f}")
    print(f"[{label}] train_ari={train_ari:.6f}")
    print(f"[{label}] test_ari={test_ari:.6f}")
    print(f"[{label}] train_inertia={train_inertia:.6f}")
    print(f"[{label}] test_inertia={test_inertia:.6f}")
    print(f"[{label}] iterations={iterations}")


def print_pca_metrics(
    *,
    label: str,
    model: object,
    X_train: ArrayLike,
    X_test: ArrayLike,
    fit_time_sec: float,
    predict_time_sec: float,
) -> None:
    """Print train/test metrics for a fitted PCA model."""

    X_train_array = np.asarray(X_train, dtype=float)
    X_test_array = np.asarray(X_test, dtype=float)

    train_transformed = np.asarray(model.transform(X_train_array), dtype=float)
    test_transformed = np.asarray(model.transform(X_test_array), dtype=float)

    train_reconstructed = np.asarray(model.inverse_transform(train_transformed), dtype=float)
    test_reconstructed = np.asarray(model.inverse_transform(test_transformed), dtype=float)

    train_reconstruction_mse = float(np.mean((X_train_array - train_reconstructed) ** 2))
    test_reconstruction_mse = float(np.mean((X_test_array - test_reconstructed) ** 2))
    explained_variance_ratio = getattr(model, "explained_variance_ratio_", np.array([]))
    cumulative_explained_variance = float(np.sum(explained_variance_ratio))

    print(f"[{label}] fit_time_sec={fit_time_sec:.6f}")
    print(f"[{label}] predict_time_sec={predict_time_sec:.6f}")
    print(f"[{label}] train_reconstruction_mse={train_reconstruction_mse:.6f}")
    print(f"[{label}] test_reconstruction_mse={test_reconstruction_mse:.6f}")
    print(f"[{label}] cumulative_explained_variance={cumulative_explained_variance:.6f}")
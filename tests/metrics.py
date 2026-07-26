"""Helpers for printing evaluation metrics in tests only.

These helpers keep reporting logic out of the library code while still making
it easy to print consistent timing and quality metrics during pytest runs.
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike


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
    X: ArrayLike,
    y: ArrayLike,
    fit_time_sec: float,
    predict_time_sec: float,
) -> None:
    """Print a compact metrics block for a fitted regression model."""

    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y, dtype=float)
    predictions = np.asarray(model.predict(X_array), dtype=float)

    mse = float(np.mean((y_array - predictions) ** 2))
    r2 = float(model.score(X_array, y_array))
    loss_history = getattr(model, "loss_history_", [])
    final_loss = float(loss_history[-1]) if loss_history else float("nan")
    iterations = getattr(model, "n_iter_", None)

    print(f"[{label}] fit_time_sec={fit_time_sec:.6f}")
    print(f"[{label}] predict_time_sec={predict_time_sec:.6f}")
    print(f"[{label}] r2={r2:.6f}")
    print(f"[{label}] mse={mse:.6f}")
    print(f"[{label}] final_objective={final_loss:.6f}")
    print(f"[{label}] iterations={iterations}")


def print_classification_metrics(
    *,
    label: str,
    model: object,
    X: ArrayLike,
    y: ArrayLike,
    fit_time_sec: float,
    predict_time_sec: float,
) -> None:
    """Print a compact metrics block for a fitted classification model."""

    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y)
    predictions = np.asarray(model.predict(X_array))

    accuracy = float(np.mean(predictions == y_array))
    loss_history = getattr(model, "loss_history_", [])
    final_loss = float(loss_history[-1]) if loss_history else None
    iterations = getattr(model, "n_iter_", None)

    print(f"[{label}] fit_time_sec={fit_time_sec:.6f}")
    print(f"[{label}] predict_time_sec={predict_time_sec:.6f}")
    print(f"[{label}] accuracy={accuracy:.6f}")
    if final_loss is None:
        print(f"[{label}] final_loss=n/a")
    else:
        print(f"[{label}] final_loss={final_loss:.6f}")
    print(f"[{label}] iterations={iterations}")
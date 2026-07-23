from __future__ import annotations

from time import perf_counter

import numpy as np
import pytest

from ml.linear_regression import LinearRegression
from tests.metrics import print_regression_metrics


def test_normal_equation_matches_analytical_solution() -> None:
    X = np.array(
        [
            [1.0, 2.0],
            [2.0, 0.0],
            [3.0, 1.0],
            [4.0, 3.0],
        ]
    )
    y = np.array([5.0, 5.0, 8.0, 11.0])

    model = LinearRegression(method="normal_equation")
    model.fit(X, y)

    X_augmented = np.column_stack([np.ones(X.shape[0]), X])
    expected = np.linalg.lstsq(X_augmented, y, rcond=None)[0]

    assert np.allclose(model.intercept_, expected[0], atol=1e-10)
    assert np.allclose(model.coefficients_, expected[1:], atol=1e-10)
    assert np.allclose(model.predict(X), X_augmented @ expected, atol=1e-10)

    predictions = model.predict(X)
    residual_sum_of_squares = np.sum((y - predictions) ** 2)
    total_sum_of_squares = np.sum((y - np.mean(y)) ** 2)
    expected_r2 = 1.0 - residual_sum_of_squares / total_sum_of_squares
    assert model.score(X, y) == pytest.approx(expected_r2, abs=1e-10)


def test_gradient_descent_converges_to_closed_form_solution() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 3))
    true_coefficients = np.array([2.5, -1.0, 0.75])
    true_intercept = -3.2
    noise = rng.normal(scale=0.05, size=200)
    y = X @ true_coefficients + true_intercept + noise

    closed_form = LinearRegression(method="normal_equation")
    closed_form.fit(X, y)

    gradient_descent = LinearRegression(
        method="gradient_descent",
        learning_rate=0.1,
        max_iter=5000,
        tolerance=1e-12,
    )

    fit_start = perf_counter()
    gradient_descent.fit(X, y)
    fit_time_sec = perf_counter() - fit_start

    predict_start = perf_counter()
    _ = gradient_descent.predict(X)
    predict_time_sec = perf_counter() - predict_start

    print_regression_metrics(
        label="linear_regression_gradient_descent",
        model=gradient_descent,
        X=X,
        y=y,
        fit_time_sec=fit_time_sec,
        predict_time_sec=predict_time_sec,
    )

    assert gradient_descent.loss_history_
    assert gradient_descent.loss_history_[0] > gradient_descent.loss_history_[-1]
    assert np.allclose(gradient_descent.intercept_, closed_form.intercept_, atol=1e-2)
    assert np.allclose(
        gradient_descent.coefficients_, closed_form.coefficients_, atol=1e-2
    )


def test_l2_regularization_does_not_penalize_intercept() -> None:
    X = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
    y = np.array([3.0, 5.0, 7.0, 9.0, 11.0])

    unregularized = LinearRegression(method="normal_equation")
    unregularized.fit(X, y)

    regularized = LinearRegression(method="normal_equation", regularization_strength=100.0)
    regularized.fit(X, y)

    assert regularized.intercept_ == pytest.approx(unregularized.intercept_, abs=1e-10)
    assert np.isclose(regularized.intercept_, np.mean(y), atol=1e-10)
    assert abs(regularized.coefficients_[0]) < abs(unregularized.coefficients_[0])


def test_invalid_shapes_raise_value_error() -> None:
    model = LinearRegression()
    with pytest.raises(ValueError):
        model.fit(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))

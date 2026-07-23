"""Linear regression from first principles.

This module implements ordinary least squares linear regression with two
training strategies:

1. Closed-form solution via the normal equation.
2. Batch gradient descent with optional L2 regularization.

The intercept term is never regularized.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


TrainingMethod = Literal["normal_equation", "gradient_descent"]


@dataclass
class LinearRegression:
    """Ordinary least squares linear regression.

    Parameters
    ----------
    fit_intercept:
        Whether to learn an intercept term.

    method:
        Training method:
        - "normal_equation": closed-form solution
        - "gradient_descent": batch gradient descent

    learning_rate:
        Step size used by gradient descent.

    max_iter:
        Maximum number of gradient descent iterations.

    tolerance:
        Stop when the absolute change in objective between consecutive
        iterations falls below this value.

    regularization_strength:
        L2 regularization strength. The intercept is never regularized.

    random_state:
        Reserved for future extensions. Not currently used.
    """

    fit_intercept: bool = True
    method: TrainingMethod = "normal_equation"
    learning_rate: float = 0.01
    max_iter: int = 1000
    tolerance: float = 1e-6
    regularization_strength: float = 0.0
    random_state: int | None = None

    coefficients_: np.ndarray | None = field(init=False, default=None)
    intercept_: float = field(init=False, default=0.0)
    loss_history_: list[float] = field(init=False, default_factory=list)
    n_iter_: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Validate hyperparameters after initialization."""

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")

        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")

        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")

        if self.regularization_strength < 0:
            raise ValueError("regularization_strength must be non-negative")

        if self.method not in {"normal_equation", "gradient_descent"}:
            raise ValueError(f"Unknown training method: {self.method}")

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearRegression":
        """Fit the model to the training data."""

        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")

        if y_array.ndim != 1:
            raise ValueError("y must be a 1D array")

        if X_array.shape[0] != y_array.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples"
            )

        if X_array.shape[0] == 0:
            raise ValueError("X and y must contain at least one sample")

        if X_array.shape[1] == 0:
            raise ValueError("X must contain at least one feature")

        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        if not np.all(np.isfinite(y_array)):
            raise ValueError("y must contain only finite values")

        if self.method == "normal_equation":
            self._fit_normal_equation(X_array, y_array)
        else:
            self._fit_gradient_descent(X_array, y_array)

        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict target values for the provided samples."""

        self._check_is_fitted()

        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X_array.shape[1] != self.coefficients_.shape[0]:
            raise ValueError(
                f"X must contain {self.coefficients_.shape[0]} features"
            )

        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        predictions = X_array @ self.coefficients_

        if self.fit_intercept:
            predictions = predictions + self.intercept_

        return predictions

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the coefficient of determination R^2."""

        y_true = np.asarray(y, dtype=float)

        if y_true.ndim != 1:
            raise ValueError("y must be a 1D array")

        y_pred = self.predict(X)

        if y_true.shape[0] != y_pred.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples"
            )

        residual_sum_of_squares = float(
            np.sum((y_true - y_pred) ** 2)
        )

        total_sum_of_squares = float(
            np.sum((y_true - np.mean(y_true)) ** 2)
        )

        if total_sum_of_squares == 0.0:
            return 1.0 if residual_sum_of_squares == 0.0 else 0.0

        return 1.0 - residual_sum_of_squares / total_sum_of_squares

    def _fit_normal_equation(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> None:
        """Fit using the closed-form normal equation."""

        X_augmented = self._augment_features(X)

        n_features = X_augmented.shape[1]

        # Regularization matrix.
        #
        # If an intercept is present:
        #
        #     [0 0 0]
        #     [0 1 0]
        #     [0 0 1]
        #
        # so that the intercept is not regularized.
        regularization_matrix = np.eye(n_features)

        if self.fit_intercept:
            regularization_matrix[0, 0] = 0.0

        regularization_matrix *= self.regularization_strength

        # Solve:
        #
        # (X^T X + λI) β = X^T y
        #
        normal_matrix = (
            X_augmented.T @ X_augmented
            + regularization_matrix
        )

        target_vector = X_augmented.T @ y

        try:
            parameters = np.linalg.solve(
                normal_matrix,
                target_vector,
            )
        except np.linalg.LinAlgError:
            # Handles singular / ill-conditioned systems.
            parameters = np.linalg.pinv(normal_matrix) @ target_vector

        self._set_parameters(parameters)

        # Store the SAME objective optimized by gradient descent.
        self.loss_history_ = [
            self._objective(X, y, parameters)
        ]

        self.n_iter_ = 1

    def _fit_gradient_descent(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> None:
        """Fit using batch gradient descent."""

        X_augmented = self._augment_features(X)

        n_samples, n_parameters = X_augmented.shape

        # Initial parameter values.
        parameters = np.zeros(n_parameters, dtype=float)

        self.loss_history_ = []

        for iteration in range(self.max_iter):

            # Predictions:
            #
            #     ŷ = Xβ
            #
            predictions = X_augmented @ parameters

            # Errors:
            #
            #     e = ŷ - y
            #
            errors = predictions - y

            # Gradient of:
            #
            #     (1 / 2n) ||Xβ - y||²
            #
            gradient = (
                X_augmented.T @ errors
            ) / n_samples

            # L2 regularization.
            #
            # Gradient contribution:
            #
            #     λβ / n
            #
            # The intercept is excluded.
            if self.regularization_strength > 0.0:

                regularization_gradient = (
                    self.regularization_strength
                    * parameters
                    / n_samples
                )

                if self.fit_intercept:
                    regularization_gradient[0] = 0.0

                gradient += regularization_gradient

            # Gradient descent update:
            #
            #     β ← β - α∇J
            #
            parameters -= self.learning_rate * gradient

            loss = self._objective(
                X,
                y,
                parameters,
            )

            self.loss_history_.append(loss)

            self.n_iter_ = iteration + 1

            # Early stopping.
            if iteration > 0:
                loss_change = abs(
                    self.loss_history_[-2]
                    - self.loss_history_[-1]
                )

                if loss_change < self.tolerance:
                    break

        self._set_parameters(parameters)

    def _augment_features(self, X: np.ndarray) -> np.ndarray:
        """Add a column of ones when an intercept is used."""

        if self.fit_intercept:
            intercept_column = np.ones(
                (X.shape[0], 1),
                dtype=float,
            )

            return np.hstack(
                (intercept_column, X)
            )

        return X

    def _set_parameters(
        self,
        parameters: np.ndarray,
    ) -> None:
        """Split the parameter vector into intercept and coefficients."""

        if self.fit_intercept:
            self.intercept_ = float(parameters[0])
            self.coefficients_ = parameters[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coefficients_ = parameters.copy()

    def _objective(
        self,
        X: np.ndarray,
        y: np.ndarray,
        parameters: np.ndarray,
    ) -> float:
        """Return the training objective including L2 regularization.

        Objective:

            1/(2n) * ||Xβ - y||²
            + λ/(2n) * ||β||²

        The intercept is excluded from the regularization term.
        """

        X_augmented = self._augment_features(X)

        predictions = X_augmented @ parameters
        errors = predictions - y

        n_samples = X.shape[0]

        loss = float(
            np.sum(errors ** 2) / (2 * n_samples)
        )

        if self.regularization_strength > 0.0:

            weights = (
                parameters[1:]
                if self.fit_intercept
                else parameters
            )

            loss += (
                self.regularization_strength
                / (2 * n_samples)
            ) * float(np.sum(weights ** 2))

        return loss

    def _check_is_fitted(self) -> None:
        """Raise an error if the model has not been fitted."""

        if self.coefficients_ is None:
            raise ValueError(
                "This LinearRegression instance is not fitted yet"
            )
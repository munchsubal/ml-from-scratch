"""Binary logistic regression from first principles.

This module implements logistic regression for binary classification using
batch gradient descent and optional L2 regularization. The intercept term is
never regularized.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class LogisticRegression:
    """Binary logistic regression classifier.

    Parameters
    ----------
    fit_intercept:
        Whether to learn an intercept term.
    learning_rate:
        Gradient-descent step size.
    max_iter:
        Maximum number of gradient-descent iterations.
    tolerance:
        Stop when the absolute change in loss between iterations falls below
        this threshold.
    regularization_strength:
        L2 regularization strength. The intercept is never regularized.
    random_state:
        Reserved for future extensions. The current implementation is fully
        deterministic and does not use randomness.
    """

    fit_intercept: bool = True
    learning_rate: float = 0.1
    max_iter: int = 1000
    tolerance: float = 1e-6
    regularization_strength: float = 0.0
    random_state: int | None = None

    coefficients_: np.ndarray | None = field(init=False, default=None)
    intercept_: float = field(init=False, default=0.0)
    classes_: np.ndarray | None = field(init=False, default=None)
    loss_history_: list[float] = field(init=False, default_factory=list)
    n_iter_: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        if self.regularization_strength < 0:
            raise ValueError("regularization_strength must be non-negative")

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LogisticRegression":
        """Fit the classifier to binary-labeled data."""

        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if y_array.ndim != 1:
            raise ValueError("y must be a 1D array")
        if X_array.shape[0] != y_array.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if X_array.shape[0] == 0:
            raise ValueError("X and y must contain at least one sample")
        if X_array.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        classes = np.unique(y_array)
        if classes.size != 2:
            raise ValueError("LogisticRegression requires exactly two classes")
        if not np.array_equal(classes, np.array([0, 1])):
            raise ValueError("y must contain binary labels encoded as 0 and 1")

        y_binary = y_array.astype(float)
        if not np.all(np.isfinite(y_binary)):
            raise ValueError("y must contain only finite values")

        self.classes_ = classes
        self._fit_gradient_descent(X_array, y_binary)
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Return class probabilities for each sample.

        The result has shape ``(n_samples, 2)`` with columns corresponding to
        classes 0 and 1.
        """

        self._check_is_fitted()
        X_array = np.asarray(X, dtype=float)
        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[1] != self.coefficients_.shape[0]:
            raise ValueError(f"X must contain {self.coefficients_.shape[0]} features")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        logits = self._linear_output(X_array)
        positive_probability = self._sigmoid(logits)
        negative_probability = 1.0 - positive_probability
        return np.column_stack([negative_probability, positive_probability])

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict binary class labels."""

        probabilities = self.predict_proba(X)[:, 1]
        return (probabilities >= 0.5).astype(int)

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return classification accuracy."""

        y_true = np.asarray(y)
        if y_true.ndim != 1:
            raise ValueError("y must be a 1D array")
        y_pred = self.predict(X)
        if y_true.shape[0] != y_pred.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        return float(np.mean(y_pred == y_true))

    def _fit_gradient_descent(self, X: np.ndarray, y: np.ndarray) -> None:
        X_augmented = self._augment_features(X)
        n_samples, n_parameters = X_augmented.shape
        parameters = np.zeros(n_parameters, dtype=float)
        self.loss_history_ = []

        for iteration in range(self.max_iter):
            logits = X_augmented @ parameters
            probabilities = self._sigmoid(logits)
            errors = probabilities - y
            gradient = (X_augmented.T @ errors) / n_samples

            if self.regularization_strength > 0.0:
                regularization_gradient = (
                    self.regularization_strength * parameters / n_samples
                )
                if self.fit_intercept:
                    regularization_gradient[0] = 0.0
                gradient = gradient + regularization_gradient

            parameters = parameters - self.learning_rate * gradient

            loss = self._binary_cross_entropy(X_augmented, y, parameters)
            self.loss_history_.append(loss)
            self.n_iter_ = iteration + 1

            if iteration > 0 and abs(self.loss_history_[-2] - self.loss_history_[-1]) < self.tolerance:
                break

        self._set_parameters(parameters)

    def _augment_features(self, X: np.ndarray) -> np.ndarray:
        if self.fit_intercept:
            intercept_column = np.ones((X.shape[0], 1), dtype=float)
            return np.hstack((intercept_column, X))
        return X

    def _set_parameters(self, parameters: np.ndarray) -> None:
        if self.fit_intercept:
            self.intercept_ = float(parameters[0])
            self.coefficients_ = parameters[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coefficients_ = parameters.copy()

    def _linear_output(self, X: np.ndarray) -> np.ndarray:
        logits = X @ self.coefficients_
        if self.fit_intercept:
            logits = logits + self.intercept_
        return logits

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        positive_mask = z >= 0
        negative_mask = ~positive_mask
        result = np.empty_like(z, dtype=float)
        result[positive_mask] = 1.0 / (1.0 + np.exp(-z[positive_mask]))
        exp_z = np.exp(z[negative_mask])
        result[negative_mask] = exp_z / (1.0 + exp_z)
        return result

    def _binary_cross_entropy(
        self,
        X_augmented: np.ndarray,
        y: np.ndarray,
        parameters: np.ndarray,
    ) -> float:
        logits = X_augmented @ parameters
        probabilities = self._sigmoid(logits)
        clipped = np.clip(probabilities, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        loss = -np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped))

        if self.regularization_strength > 0.0:
            weights = parameters[1:] if self.fit_intercept else parameters
            loss += (self.regularization_strength / (2 * X_augmented.shape[0])) * float(np.sum(weights**2))

        return float(loss)

    def _check_is_fitted(self) -> None:
        if self.coefficients_ is None or self.classes_ is None:
            raise ValueError("This LogisticRegression instance is not fitted yet")
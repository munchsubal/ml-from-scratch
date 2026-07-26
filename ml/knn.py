"""K-nearest neighbors classification from first principles.

This module implements a brute-force KNN classifier using Euclidean distance
and majority voting with deterministic tie handling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class KNNClassifier:
    """K-nearest neighbors classifier.

    Parameters
    ----------
    n_neighbors:
        Number of neighbors (k) to use for majority voting.
    """

    n_neighbors: int = 5
    _X_train: np.ndarray | None = field(init=False, default=None)
    _y_train: np.ndarray | None = field(init=False, default=None)
    classes_: np.ndarray | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not isinstance(self.n_neighbors, int):
            raise ValueError("n_neighbors must be an integer")
        if self.n_neighbors <= 0:
            raise ValueError("n_neighbors must be positive")

    def fit(self, X: ArrayLike, y: ArrayLike) -> "KNNClassifier":
        """Store the training data for nearest-neighbor lookup."""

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
        if self.n_neighbors > X_array.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training samples")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        self._X_train = X_array
        self._y_train = y_array
        self.classes_ = np.unique(y_array)
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict class labels for input samples."""

        self._check_is_fitted()
        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[1] != self._X_train.shape[1]:
            raise ValueError(f"X must contain {self._X_train.shape[1]} features")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        predictions = [self._predict_single(sample) for sample in X_array]
        return np.asarray(predictions)

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return classification accuracy."""

        y_true = np.asarray(y)
        if y_true.ndim != 1:
            raise ValueError("y must be a 1D array")

        y_pred = self.predict(X)
        if y_pred.shape[0] != y_true.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        return float(np.mean(y_pred == y_true))

    def _predict_single(self, sample: np.ndarray) -> np.generic:
        differences = self._X_train - sample
        distances = np.sqrt(np.sum(differences * differences, axis=1))

        neighbor_indices = np.argpartition(distances, self.n_neighbors - 1)[: self.n_neighbors]
        neighbor_labels = self._y_train[neighbor_indices]

        unique_labels, counts = np.unique(neighbor_labels, return_counts=True)
        max_count = np.max(counts)
        tied_labels = unique_labels[counts == max_count]

        # np.unique sorts labels, so this is deterministic for ties.
        return tied_labels[0]

    def _check_is_fitted(self) -> None:
        if self._X_train is None or self._y_train is None or self.classes_ is None:
            raise ValueError("This KNNClassifier instance is not fitted yet")
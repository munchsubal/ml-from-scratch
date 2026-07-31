"""Random forest classification from first principles.

This module implements a simple random forest classifier by combining
bootstrap sampling, random feature subspaces, and the existing
DecisionTreeClassifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

import numpy as np
from numpy.typing import ArrayLike

from ml.decision_tree import DecisionTreeClassifier


@dataclass
class RandomForestClassifier:
    """Random forest classifier built from decision trees.

    Parameters
    ----------
    n_estimators:
        Number of trees in the forest.
    max_depth:
        Maximum depth passed to each decision tree.
    max_features:
        Number of features sampled for each tree. Accepts an integer count,
        ``"sqrt"``, ``"log2"``, a float fraction in ``(0, 1]``, or ``None``
        to use all features.
    min_samples_split:
        Minimum number of samples required to attempt a split in each tree.
    min_samples_leaf:
        Minimum number of samples required in each leaf of each tree.
    random_state:
        Seed for reproducible bootstrap sampling and feature selection.
    """

    n_estimators: int = 100
    max_depth: int | None = None
    max_features: int | float | str | None = "sqrt"
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    random_state: int | None = None
    estimators_: list[DecisionTreeClassifier] = field(init=False, default_factory=list)
    feature_indices_: list[np.ndarray] = field(init=False, default_factory=list)
    classes_: np.ndarray | None = field(init=False, default=None)
    n_features_in_: int | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.n_estimators <= 0:
            raise ValueError("n_estimators must be positive")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("max_depth must be non-negative or None")
        if isinstance(self.max_features, int) and self.max_features <= 0:
            raise ValueError("max_features as an integer must be positive")
        if isinstance(self.max_features, float) and not (0.0 < self.max_features <= 1.0):
            raise ValueError("max_features as a float must be in the interval (0, 1]")
        if isinstance(self.max_features, str) and self.max_features not in {"sqrt", "log2"}:
            raise ValueError("max_features must be one of: int, float, 'sqrt', 'log2', or None")

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RandomForestClassifier":
        """Fit the forest on the provided training data."""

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

        self.classes_ = np.unique(y_array)
        self.n_features_in_ = X_array.shape[1]
        self.estimators_ = []
        self.feature_indices_ = []

        rng = np.random.default_rng(self.random_state)

        for tree_index in range(self.n_estimators):
            bootstrap_indices = rng.integers(0, X_array.shape[0], size=X_array.shape[0])
            bootstrap_X = X_array[bootstrap_indices]
            bootstrap_y = y_array[bootstrap_indices]

            feature_indices = self._sample_features(rng, X_array.shape[1])
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(bootstrap_X[:, feature_indices], bootstrap_y)
            self.estimators_.append(tree)
            self.feature_indices_.append(feature_indices)

        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict class labels by majority vote across trees."""

        self._check_is_fitted()
        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(f"X must contain {self.n_features_in_} features")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        tree_predictions = np.asarray(
            [
                tree.predict(X_array[:, feature_indices])
                for tree, feature_indices in zip(self.estimators_, self.feature_indices_)
            ]
        )

        predictions = []
        for sample_index in range(X_array.shape[0]):
            sample_votes = tree_predictions[:, sample_index]
            labels, counts = np.unique(sample_votes, return_counts=True)
            winning_labels = labels[counts == counts.max()]
            predictions.append(winning_labels[0])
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

    def _sample_features(self, rng: np.random.Generator, n_features: int) -> np.ndarray:
        n_selected_features = self._resolve_max_features(n_features)
        feature_indices = rng.choice(n_features, size=n_selected_features, replace=False)
        return np.sort(feature_indices)

    def _resolve_max_features(self, n_features: int) -> int:
        if self.max_features is None:
            return n_features
        if isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        if isinstance(self.max_features, float):
            return max(1, int(round(self.max_features * n_features)))
        if self.max_features == "sqrt":
            return max(1, int(sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        raise ValueError("Invalid max_features value")

    def _check_is_fitted(self) -> None:
        if not self.estimators_ or self.classes_ is None or self.n_features_in_ is None:
            raise ValueError("This RandomForestClassifier instance is not fitted yet")

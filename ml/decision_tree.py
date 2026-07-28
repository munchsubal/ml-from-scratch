"""Decision tree classification from first principles.

This module implements a binary decision tree classifier using Gini impurity,
recursive split search, and deterministic tie handling for leaf predictions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class _TreeNode:
    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    prediction: object | None = None
    impurity: float = 0.0
    n_samples: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


@dataclass
class DecisionTreeClassifier:
    """Binary decision tree classifier.

    Parameters
    ----------
    max_depth:
        Maximum depth of the tree. If ``None``, the tree can grow until other
        stopping criteria are met. The root node has depth 0.
    min_samples_split:
        Minimum number of samples required to attempt a split.
    min_samples_leaf:
        Minimum number of samples required in each leaf after a split.
    """

    max_depth: int | None = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    root_: _TreeNode | None = field(init=False, default=None)
    classes_: np.ndarray | None = field(init=False, default=None)
    n_features_in_: int | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("max_depth must be non-negative or None")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")

    def fit(self, X: ArrayLike, y: ArrayLike) -> "DecisionTreeClassifier":
        """Fit the decision tree to the training data."""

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
        self.root_ = self._build_tree(X_array, y_array, depth=0)
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict class labels for input samples."""

        self._check_is_fitted()
        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(f"X must contain {self.n_features_in_} features")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        predictions = [self._predict_single(sample, self.root_) for sample in X_array]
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

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        node = _TreeNode(
            impurity=self._gini(y),
            n_samples=y.shape[0],
            prediction=self._majority_class(y),
        )

        if self._should_stop(X, y, depth):
            return node

        best_split = self._best_split(X, y)
        if best_split is None:
            return node

        feature_index, threshold, left_mask = best_split
        right_mask = ~left_mask

        node.feature_index = feature_index
        node.threshold = threshold
        node.left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return node

    def _should_stop(self, X: np.ndarray, y: np.ndarray, depth: int) -> bool:
        if y.size < self.min_samples_split:
            return True
        if self.max_depth is not None and depth >= self.max_depth:
            return True
        if np.unique(y).size == 1:
            return True
        return False

    def _best_split(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[int, float, np.ndarray] | None:
        parent_impurity = self._gini(y)
        best_gain = 0.0
        best_feature_index: int | None = None
        best_threshold: float | None = None
        best_mask: np.ndarray | None = None

        n_samples, n_features = X.shape

        for feature_index in range(n_features):
            feature_values = X[:, feature_index]
            unique_values = np.unique(feature_values)
            if unique_values.size < 2:
                continue

            thresholds = (unique_values[:-1] + unique_values[1:]) / 2.0
            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                left_count = int(np.sum(left_mask))
                right_count = n_samples - left_count

                if left_count < self.min_samples_leaf or right_count < self.min_samples_leaf:
                    continue

                left_impurity = self._gini(y[left_mask])
                right_impurity = self._gini(y[right_mask])
                weighted_impurity = (
                    (left_count / n_samples) * left_impurity
                    + (right_count / n_samples) * right_impurity
                )
                gain = parent_impurity - weighted_impurity

                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feature_index = feature_index
                    best_threshold = float(threshold)
                    best_mask = left_mask
                elif abs(gain - best_gain) <= 1e-12 and best_mask is not None:
                    if feature_index < best_feature_index or (
                        feature_index == best_feature_index and float(threshold) < best_threshold
                    ):
                        best_feature_index = feature_index
                        best_threshold = float(threshold)
                        best_mask = left_mask

        if best_feature_index is None or best_mask is None or best_threshold is None:
            return None

        return best_feature_index, best_threshold, best_mask

    def _predict_single(self, sample: np.ndarray, node: _TreeNode) -> object:
        while not node.is_leaf:
            if sample[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.prediction

    def _gini(self, y: np.ndarray) -> float:
        if y.size == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return float(1.0 - np.sum(probabilities**2))

    def _majority_class(self, y: np.ndarray) -> object:
        labels, counts = np.unique(y, return_counts=True)
        return labels[counts == counts.max()][0]

    def _check_is_fitted(self) -> None:
        if self.root_ is None or self.classes_ is None or self.n_features_in_ is None:
            raise ValueError("This DecisionTreeClassifier instance is not fitted yet")
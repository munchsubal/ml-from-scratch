"""K-means clustering from first principles.

This module implements Lloyd's algorithm with k-means++ initialization,
deterministic seeding, and a small, educational public API.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class KMeans:
    """K-means clustering estimator.

    Parameters
    ----------
    n_clusters:
        Number of clusters to form.
    max_iter:
        Maximum number of Lloyd iterations.
    tol:
        Convergence threshold on the maximum centroid shift.
    random_state:
        Seed for centroid initialization.
    """

    n_clusters: int = 8
    max_iter: int = 300
    tol: float = 1e-4
    random_state: int | None = None
    cluster_centers_: np.ndarray | None = field(init=False, default=None)
    labels_: np.ndarray | None = field(init=False, default=None)
    inertia_: float | None = field(init=False, default=None)
    n_iter_: int | None = field(init=False, default=None)
    n_features_in_: int | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.n_clusters <= 0:
            raise ValueError("n_clusters must be positive")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.tol <= 0:
            raise ValueError("tol must be positive")

    def fit(self, X: ArrayLike) -> "KMeans":
        """Fit the model to the input data."""

        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[0] == 0:
            raise ValueError("X must contain at least one sample")
        if X_array.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if self.n_clusters > X_array.shape[0]:
            raise ValueError("n_clusters cannot exceed the number of samples")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        self.n_features_in_ = X_array.shape[1]
        rng = np.random.default_rng(self.random_state)
        centers = self._initialize_centers(X_array, rng)

        labels = np.zeros(X_array.shape[0], dtype=int)
        for iteration in range(1, self.max_iter + 1):
            labels = self._assign_clusters(X_array, centers)
            updated_centers = centers.copy()

            for cluster_index in range(self.n_clusters):
                cluster_members = X_array[labels == cluster_index]
                if cluster_members.size == 0:
                    continue
                updated_centers[cluster_index] = cluster_members.mean(axis=0)

            max_shift = float(np.max(np.linalg.norm(updated_centers - centers, axis=1)))
            centers = updated_centers
            if max_shift <= self.tol:
                self.n_iter_ = iteration
                break
        else:
            self.n_iter_ = self.max_iter

        labels = self._assign_clusters(X_array, centers)
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = self._compute_inertia(X_array, centers, labels)
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Assign each sample to the nearest centroid."""

        self._check_is_fitted()
        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(f"X must contain {self.n_features_in_} features")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        return self._assign_clusters(X_array, self.cluster_centers_)

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Return distances from each sample to each centroid."""

        self._check_is_fitted()
        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(f"X must contain {self.n_features_in_} features")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        return np.linalg.norm(X_array[:, None, :] - self.cluster_centers_[None, :, :], axis=2)

    def fit_predict(self, X: ArrayLike) -> np.ndarray:
        """Fit the model and return cluster assignments for the training data."""

        return self.fit(X).labels_.copy()

    def _initialize_centers(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        centers = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        chosen_indices: list[int] = []

        first_index = int(rng.integers(0, X.shape[0]))
        chosen_indices.append(first_index)
        centers[0] = X[first_index]

        closest_squared_distances = np.sum((X - centers[0]) ** 2, axis=1)

        for center_index in range(1, self.n_clusters):
            for chosen_index in chosen_indices:
                closest_squared_distances[chosen_index] = 0.0

            total_distance = float(np.sum(closest_squared_distances))
            remaining_indices = np.setdiff1d(np.arange(X.shape[0]), np.asarray(chosen_indices), assume_unique=False)

            if total_distance <= 0.0:
                candidate_index = int(rng.choice(remaining_indices)) if remaining_indices.size else int(rng.integers(0, X.shape[0]))
            else:
                probabilities = closest_squared_distances / total_distance
                candidate_index = int(rng.choice(X.shape[0], p=probabilities))
                if candidate_index in chosen_indices and remaining_indices.size:
                    candidate_index = int(rng.choice(remaining_indices))

            chosen_indices.append(candidate_index)
            centers[center_index] = X[candidate_index]
            candidate_distances = np.sum((X - centers[center_index]) ** 2, axis=1)
            closest_squared_distances = np.minimum(closest_squared_distances, candidate_distances)

        return centers

    def _assign_clusters(self, X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        return np.argmin(distances, axis=1)

    def _compute_inertia(self, X: np.ndarray, centers: np.ndarray, labels: np.ndarray) -> float:
        squared_distances = np.sum((X - centers[labels]) ** 2, axis=1)
        return float(np.sum(squared_distances))

    def _check_is_fitted(self) -> None:
        if self.cluster_centers_ is None or self.labels_ is None or self.n_features_in_ is None:
            raise ValueError("This KMeans instance is not fitted yet")
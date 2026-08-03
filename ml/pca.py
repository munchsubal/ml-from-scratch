"""Principal component analysis from first principles.

This module implements PCA with singular value decomposition, offering a
compact educational API for dimensionality reduction and reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class PCA:
    """Principal component analysis estimator.

    Parameters
    ----------
    n_components:
        Number of principal components to retain. If ``None``, all components
        are kept.
    """

    n_components: int | None = None
    components_: np.ndarray | None = field(init=False, default=None)
    mean_: np.ndarray | None = field(init=False, default=None)
    explained_variance_: np.ndarray | None = field(init=False, default=None)
    explained_variance_ratio_: np.ndarray | None = field(init=False, default=None)
    singular_values_: np.ndarray | None = field(init=False, default=None)
    n_samples_: int | None = field(init=False, default=None)
    n_features_in_: int | None = field(init=False, default=None)
    n_components_: int | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.n_components is not None and self.n_components <= 0:
            raise ValueError("n_components must be positive or None")

    def fit(self, X: ArrayLike) -> "PCA":
        """Fit PCA to the input data."""

        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[0] == 0:
            raise ValueError("X must contain at least one sample")
        if X_array.shape[1] == 0:
            raise ValueError("X must contain at least one feature")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        self.n_samples_ = X_array.shape[0]
        self.n_features_in_ = X_array.shape[1]
        self.n_components_ = self._resolve_n_components(X_array.shape[0], X_array.shape[1])

        self.mean_ = X_array.mean(axis=0)
        centered = X_array - self.mean_

        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        self.singular_values_ = singular_values[: self.n_components_]
        self.components_ = vt[: self.n_components_]

        if X_array.shape[0] > 1:
            explained_variance = (singular_values**2) / (X_array.shape[0] - 1)
        else:
            explained_variance = np.zeros_like(singular_values)

        total_variance = float(np.sum(explained_variance))
        self.explained_variance_ = explained_variance[: self.n_components_]
        if total_variance > 0.0:
            self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        else:
            self.explained_variance_ratio_ = np.zeros_like(self.explained_variance_)

        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Project data onto the fitted principal components."""

        self._check_is_fitted()
        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a 2D array")
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError(f"X must contain {self.n_features_in_} features")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X must contain only finite values")

        centered = X_array - self.mean_
        return centered @ self.components_.T

    def inverse_transform(self, X_transformed: ArrayLike) -> np.ndarray:
        """Reconstruct data from principal-component coordinates."""

        self._check_is_fitted()
        X_array = np.asarray(X_transformed, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X_transformed must be a 2D array")
        if X_array.shape[1] != self.n_components_:
            raise ValueError(f"X_transformed must contain {self.n_components_} features")
        if not np.all(np.isfinite(X_array)):
            raise ValueError("X_transformed must contain only finite values")

        return X_array @ self.components_ + self.mean_

    def fit_transform(self, X: ArrayLike) -> np.ndarray:
        """Fit the model and return the transformed data."""

        return self.fit(X).transform(X)

    def _resolve_n_components(self, n_samples: int, n_features: int) -> int:
        max_components = min(n_samples, n_features)
        if self.n_components is None:
            return max_components
        if self.n_components > max_components:
            raise ValueError("n_components cannot exceed min(n_samples, n_features)")
        return self.n_components

    def _check_is_fitted(self) -> None:
        if (
            self.components_ is None
            or self.mean_ is None
            or self.explained_variance_ is None
            or self.explained_variance_ratio_ is None
            or self.singular_values_ is None
            or self.n_samples_ is None
            or self.n_features_in_ is None
            or self.n_components_ is None
        ):
            raise ValueError("This PCA instance is not fitted yet")
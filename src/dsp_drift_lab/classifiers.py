"""Small, dependency-free classifiers used by the drift experiments.

The goal is a transparent baseline, not state-of-the-art accuracy: a shrinkage
linear discriminant analysis (LDA) classifier trained on one batch and tested
on later batches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Standardizer:
    """Per-feature z-score transform fitted on a reference set."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> Standardizer:
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[0] < 2:
            raise ValueError("X must be a 2-D array with at least two samples")
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        std = np.where(std < 1e-12, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.mean.size:
            raise ValueError("X has the wrong shape")
        return (values - self.mean) / self.std


class ShrinkageLDA:
    """LDA with covariance shrinkage, implemented with NumPy only."""

    def __init__(self, shrinkage: float = 0.1) -> None:
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError("shrinkage must be in [0, 1]")
        self.shrinkage = float(shrinkage)
        self.classes_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> ShrinkageLDA:
        values = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=int).reshape(-1)
        if values.ndim != 2 or values.shape[0] != labels.size:
            raise ValueError("X and y have incompatible shapes")
        classes = np.unique(labels)
        if classes.size < 2:
            raise ValueError("at least two classes are required")

        means = np.vstack([values[labels == cls].mean(axis=0) for cls in classes])
        centered = values - means[np.searchsorted(classes, labels)]
        degrees = max(1, values.shape[0] - classes.size)
        covariance = centered.T @ centered / degrees

        # Shrink toward an isotropic covariance; this keeps the 128x128 system
        # well conditioned even with the small calibration subsets used here.
        scale = float(np.trace(covariance) / covariance.shape[0])
        covariance = (1.0 - self.shrinkage) * covariance + self.shrinkage * scale * np.eye(
            covariance.shape[0]
        )
        precision = np.linalg.pinv(covariance)
        coef = means @ precision
        intercept = -0.5 * np.sum(means * coef, axis=1)

        self.classes_ = classes
        self.coef_ = coef
        self.intercept_ = intercept
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("the classifier has not been fitted")
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.coef_.shape[1]:
            raise ValueError("X has the wrong shape")
        return values @ self.coef_.T + self.intercept_

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("the classifier has not been fitted")
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_score_for(self, X: np.ndarray, cls: int) -> np.ndarray:
        """Return the decision score of one class (useful for ROC curves)."""

        if self.classes_ is None:
            raise RuntimeError("the classifier has not been fitted")
        matches = np.where(self.classes_ == cls)[0]
        if matches.size != 1:
            raise ValueError(f"class {cls} is not part of the fitted classifier")
        return self.decision_function(X)[:, int(matches[0])]


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correct predictions."""

    truth = np.asarray(y_true).reshape(-1)
    prediction = np.asarray(y_pred).reshape(-1)
    if truth.size != prediction.size or truth.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and equal-length")
    return float(np.mean(truth == prediction))


def train_reference_classifier(
    X_reference: np.ndarray, y_reference: np.ndarray, shrinkage: float = 0.1
) -> Tuple[Standardizer, ShrinkageLDA]:
    """Fit the standardizer and LDA on the same reference calibration set."""

    standardizer = Standardizer.fit(X_reference)
    classifier = ShrinkageLDA(shrinkage=shrinkage).fit(
        standardizer.transform(X_reference), y_reference
    )
    return standardizer, classifier

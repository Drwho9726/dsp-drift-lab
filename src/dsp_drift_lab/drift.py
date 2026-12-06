"""Baseline and regression drift compensation experiments.

Protocol
--------
- Batch 1 is the reference batch.
- For every batch, the first ``n_per_class`` samples of each class form a
  labelled calibration subset; the remaining samples form the test subset.
- A shrinkage LDA classifier is trained on the batch-1 calibration subset only.
- Raw: test the later batch without correction.
- Baseline: subtract the batch's calibration mean shift (per feature).
- Regression: fit a per-feature affine map from the batch's calibration class
  means to the batch-1 calibration class means, then apply it to the test set.

This is a supervised few-shot calibration experiment: the calibration subsets
are labelled.  The test subsets are never used to fit the correction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .classifiers import accuracy, train_reference_classifier
from .data import Batch


@dataclass(frozen=True)
class CalibrationSplit:
    """Indices of the labelled calibration subset and the held-out test subset."""

    calibration: np.ndarray
    test: np.ndarray


def select_calibration(y: np.ndarray, n_per_class: int = 20) -> CalibrationSplit:
    """Take the first ``n_per_class`` samples of each class as calibration."""

    labels = np.asarray(y, dtype=int).reshape(-1)
    if labels.size == 0:
        raise ValueError("y must not be empty")
    if n_per_class < 1:
        raise ValueError("n_per_class must be >= 1")

    calibration: List[int] = []
    test: List[int] = []
    for cls in np.unique(labels):
        indices = np.where(labels == cls)[0]
        if indices.size < 2:
            continue
        take = min(n_per_class, indices.size // 2)
        calibration.extend(int(index) for index in indices[:take])
        test.extend(int(index) for index in indices[take:])
    if not calibration or not test:
        raise ValueError("not enough samples to form calibration and test splits")
    return CalibrationSplit(
        calibration=np.asarray(sorted(calibration), dtype=int),
        test=np.asarray(sorted(test), dtype=int),
    )


def class_means(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return sorted classes and their mean feature vectors."""

    values = np.asarray(X, dtype=float)
    labels = np.asarray(y, dtype=int).reshape(-1)
    if values.ndim != 2 or values.shape[0] != labels.size:
        raise ValueError("X and y have incompatible shapes")
    classes = np.unique(labels)
    means = np.vstack([values[labels == cls].mean(axis=0) for cls in classes])
    return classes, means


def baseline_offsets(X_reference: np.ndarray, X_batch: np.ndarray) -> np.ndarray:
    """Per-feature mean shift between a batch and the reference."""

    reference = np.asarray(X_reference, dtype=float)
    batch = np.asarray(X_batch, dtype=float)
    if reference.ndim != 2 or batch.ndim != 2 or reference.shape[1] != batch.shape[1]:
        raise ValueError("X_reference and X_batch must be 2-D with equal width")
    return batch.mean(axis=0) - reference.mean(axis=0)


def apply_offsets(X: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Subtract per-feature offsets."""

    values = np.asarray(X, dtype=float)
    offset = np.asarray(offsets, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[1] != offset.size:
        raise ValueError("X and offsets have incompatible shapes")
    return values - offset


def regression_affine(
    X_reference: np.ndarray,
    y_reference: np.ndarray,
    X_batch: np.ndarray,
    y_batch: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-feature ``reference ≈ a * batch + b`` from class means.

    Only classes present in both calibration subsets are used.  If a feature has
    (almost) no class-mean variation in the batch, the slope falls back to 1.
    """

    ref_classes, ref_means = class_means(X_reference, y_reference)
    batch_classes, batch_means = class_means(X_batch, y_batch)
    common = np.intersect1d(ref_classes, batch_classes)
    if common.size < 2:
        raise ValueError("at least two common classes are required for regression")
    ref = ref_means[np.searchsorted(ref_classes, common)]
    batch = batch_means[np.searchsorted(batch_classes, common)]

    n_features = ref.shape[1]
    slopes = np.ones(n_features, dtype=float)
    intercepts = np.zeros(n_features, dtype=float)
    for feature in range(n_features):
        x = batch[:, feature]
        y = ref[:, feature]
        if float(np.ptp(x)) < 1e-12:
            slopes[feature] = 1.0
            intercepts[feature] = float(y.mean() - x.mean())
            continue
        design = np.column_stack([x, np.ones_like(x)])
        solution, *_ = np.linalg.lstsq(design, y, rcond=None)
        slopes[feature] = float(solution[0])
        intercepts[feature] = float(solution[1])
    return slopes, intercepts


def apply_affine(X: np.ndarray, slopes: np.ndarray, intercepts: np.ndarray) -> np.ndarray:
    """Apply per-feature affine correction."""

    values = np.asarray(X, dtype=float)
    slope = np.asarray(slopes, dtype=float).reshape(-1)
    intercept = np.asarray(intercepts, dtype=float).reshape(-1)
    if values.ndim != 2 or values.shape[1] != slope.size or slope.size != intercept.size:
        raise ValueError("X, slopes and intercepts have incompatible shapes")
    return values * slope + intercept


def mean_class_shift(
    X_reference: np.ndarray,
    y_reference: np.ndarray,
    X_batch: np.ndarray,
    y_batch: np.ndarray,
    scale: np.ndarray | None = None,
) -> float:
    """Mean Euclidean distance between corresponding class means.

    ``scale`` can be a per-feature standard deviation used to normalise the
    distance; without it the raw feature units are used.
    """

    ref_classes, ref_means = class_means(X_reference, y_reference)
    batch_classes, batch_means = class_means(X_batch, y_batch)
    common = np.intersect1d(ref_classes, batch_classes)
    if common.size == 0:
        raise ValueError("no common classes")
    ref = ref_means[np.searchsorted(ref_classes, common)]
    batch = batch_means[np.searchsorted(batch_classes, common)]
    difference = ref - batch
    if scale is not None:
        scale_values = np.asarray(scale, dtype=float).reshape(-1)
        if scale_values.size != difference.shape[1]:
            raise ValueError("scale has the wrong length")
        scale_values = np.where(scale_values < 1e-12, 1.0, scale_values)
        difference = difference / scale_values
    return float(np.mean(np.linalg.norm(difference, axis=1)))


def evaluate_drift(
    batches: Sequence[Batch], n_per_class: int = 20, shrinkage: float = 0.1
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    """Run raw / baseline / regression compensation across all batches."""

    if len(batches) < 2:
        raise ValueError("at least two batches are required")
    reference = batches[0]
    reference_split = select_calibration(reference.y, n_per_class)
    X_reference_cal = reference.X[reference_split.calibration]
    y_reference_cal = reference.y[reference_split.calibration]
    standardizer, classifier = train_reference_classifier(
        X_reference_cal, y_reference_cal, shrinkage=shrinkage
    )
    X_reference_cal_std = standardizer.transform(X_reference_cal)

    rows: List[Dict[str, float]] = []
    for batch in batches:
        split = select_calibration(batch.y, n_per_class)
        X_cal = standardizer.transform(batch.X[split.calibration])
        y_cal = batch.y[split.calibration]
        X_test = standardizer.transform(batch.X[split.test])
        y_test = batch.y[split.test]

        raw_prediction = classifier.predict(X_test)
        raw_accuracy = accuracy(y_test, raw_prediction)

        offsets = baseline_offsets(X_reference_cal_std, X_cal)
        baseline_prediction = classifier.predict(apply_offsets(X_test, offsets))
        baseline_accuracy = accuracy(y_test, baseline_prediction)

        slopes, intercepts = regression_affine(
            X_reference_cal_std,
            y_reference_cal,
            X_cal,
            y_cal,
        )
        regression_prediction = classifier.predict(apply_affine(X_test, slopes, intercepts))
        regression_accuracy = accuracy(y_test, regression_prediction)

        shift_before = mean_class_shift(
            X_reference_cal_std,
            y_reference_cal,
            X_cal,
            y_cal,
        )
        shift_after = mean_class_shift(
            X_reference_cal_std,
            y_reference_cal,
            apply_affine(X_cal, slopes, intercepts),
            y_cal,
        )

        rows.append(
            {
                "batch": float(batch.batch_id),
                "n_calibration": float(split.calibration.size),
                "n_test": float(split.test.size),
                "raw_accuracy": raw_accuracy,
                "baseline_accuracy": baseline_accuracy,
                "regression_accuracy": regression_accuracy,
                "class_shift_before": shift_before,
                "class_shift_after": shift_after,
            }
        )

    later = rows[1:]
    summary = {
        "mean_raw_accuracy": float(np.mean([row["raw_accuracy"] for row in later])),
        "mean_baseline_accuracy": float(np.mean([row["baseline_accuracy"] for row in later])),
        "mean_regression_accuracy": float(
            np.mean([row["regression_accuracy"] for row in later])
        ),
        "mean_shift_before": float(np.mean([row["class_shift_before"] for row in later])),
        "mean_shift_after": float(np.mean([row["class_shift_after"] for row in later])),
    }
    return rows, summary

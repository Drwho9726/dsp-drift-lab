"""Matched filtering, ROC curves and a binary gas-detection experiment."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

from .classifiers import ShrinkageLDA, Standardizer


def _as_1d(values: Iterable[float], name: str) -> np.ndarray:
    array = np.asarray(list(values), dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    return array


def matched_filter(signal: Iterable[float], template: Iterable[float]) -> np.ndarray:
    """Normalised cross-correlation of a signal with a known template.

    The template is mean-centred and unit-normalised; the returned score is the
    correlation at every valid start position (length ``len(signal) - len(template) + 1``).
    """

    values = _as_1d(signal, "signal")
    tmpl = _as_1d(template, "template")
    if tmpl.size > values.size:
        raise ValueError("template must not be longer than the signal")
    centred = tmpl - tmpl.mean()
    norm = float(np.linalg.norm(centred))
    if norm < 1e-12:
        raise ValueError("template must not be constant")
    return np.correlate(values, centred / norm, mode="valid")


def detect_delay(signal: Iterable[float], template: Iterable[float]) -> int:
    """Return the start index of the best template match."""

    scores = matched_filter(signal, template)
    return int(np.argmax(scores))


def roc_curve(scores: Iterable[float], labels: Iterable[bool]) -> Tuple[np.ndarray, np.ndarray]:
    """Return false-positive and true-positive rates for a score ranking."""

    score_values = _as_1d(scores, "scores")
    label_values = np.asarray(list(labels), dtype=bool).reshape(-1)
    if score_values.size != label_values.size:
        raise ValueError("scores and labels must have the same length")
    positives = int(label_values.sum())
    negatives = int((~label_values).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("both positive and negative labels are required")

    order = np.argsort(-score_values, kind="mergesort")
    sorted_labels = label_values[order]
    true_positive = np.cumsum(sorted_labels)
    false_positive = np.cumsum(~sorted_labels)
    tpr = true_positive / positives
    fpr = false_positive / negatives
    return (
        np.concatenate([[0.0], fpr]),
        np.concatenate([[0.0], tpr]),
    )


def auc_score(fpr: Iterable[float], tpr: Iterable[float]) -> float:
    """Area under an ROC curve via the trapezoidal rule."""

    x = _as_1d(fpr, "fpr")
    y = _as_1d(tpr, "tpr")
    if x.size != y.size:
        raise ValueError("fpr and tpr must have the same length")
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def roc_auc(
    scores: Iterable[float], labels: Iterable[bool]
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Convenience wrapper returning ``(fpr, tpr, auc)``."""

    fpr, tpr = roc_curve(scores, labels)
    return fpr, tpr, auc_score(fpr, tpr)


def synthetic_detection_experiment(
    n_trials: int = 200,
    n_samples: int = 512,
    template_length: int = 41,
    delay: int = 180,
    noise_std: float = 0.5,
    seed: int = 0,
) -> Dict[str, object]:
    """Detect a known Gaussian pulse in additive white Gaussian noise.

    Half of the trials contain the pulse, half do not.  The matched-filter peak
    is the detection statistic.
    """

    if n_trials < 2 or n_trials % 2 != 0:
        raise ValueError("n_trials must be an even integer >= 2")
    if not 0 <= delay <= n_samples - template_length:
        raise ValueError("delay is outside the valid range")
    if noise_std <= 0.0:
        raise ValueError("noise_std must be positive")

    t = np.arange(template_length, dtype=float)
    centre = 0.5 * (template_length - 1)
    template = np.exp(-0.5 * ((t - centre) / 5.0) ** 2)
    rng = np.random.default_rng(seed)

    scores = []
    labels = []
    for trial in range(n_trials):
        signal = rng.normal(0.0, noise_std, size=n_samples)
        has_pulse = trial % 2 == 1
        if has_pulse:
            signal[delay : delay + template_length] += template
        scores.append(float(np.max(matched_filter(signal, template))))
        labels.append(has_pulse)

    fpr, tpr, area = roc_auc(scores, labels)
    example_signal = rng.normal(0.0, noise_std, size=n_samples)
    example_signal[delay : delay + template_length] += template
    estimated_delay = detect_delay(example_signal, template)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc": area,
        "example_delay": estimated_delay,
        "true_delay": delay,
        "template_length": template_length,
        "noise_std": noise_std,
        "snr_proxy": float(np.linalg.norm(template) / (noise_std * np.sqrt(template_length))),
    }


def binary_lda_detection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    positive: int = 1,
    negative: int = 2,
    shrinkage: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Train a binary LDA score on one batch and evaluate it on another.

    Returns ``(scores, labels, fpr, tpr, auc)`` where ``labels`` marks the
    positive class.
    """

    train_X = np.asarray(X_train, dtype=float)
    train_y = np.asarray(y_train, dtype=int).reshape(-1)
    test_X = np.asarray(X_test, dtype=float)
    test_y = np.asarray(y_test, dtype=int).reshape(-1)
    train_mask = np.isin(train_y, [positive, negative])
    test_mask = np.isin(test_y, [positive, negative])
    if train_mask.sum() < 4 or test_mask.sum() < 2:
        raise ValueError("not enough samples for both classes")

    standardizer = Standardizer.fit(train_X[train_mask])
    classifier = ShrinkageLDA(shrinkage=shrinkage).fit(
        standardizer.transform(train_X[train_mask]), train_y[train_mask]
    )
    scores = classifier.predict_score_for(
        standardizer.transform(test_X[test_mask]), positive
    )
    labels = test_y[test_mask] == positive
    fpr, tpr, area = roc_auc(scores, labels)
    return scores, labels, fpr, tpr, area

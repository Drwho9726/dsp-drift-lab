import numpy as np
import pytest

from dsp_drift_lab.detection import (
    auc_score,
    binary_lda_detection,
    detect_delay,
    matched_filter,
    roc_auc,
    roc_curve,
    synthetic_detection_experiment,
)


def _gaussian_template(length: int = 41, width: float = 5.0) -> np.ndarray:
    t = np.arange(length, dtype=float)
    centre = 0.5 * (length - 1)
    return np.exp(-0.5 * ((t - centre) / width) ** 2)


def test_matched_filter_finds_known_delay() -> None:
    template = _gaussian_template()
    signal = np.zeros(512)
    signal[200 : 200 + template.size] = template
    assert detect_delay(signal, template) == 200


def test_matched_filter_score_shape() -> None:
    signal = np.zeros(100)
    template = _gaussian_template(21)
    scores = matched_filter(signal, template)
    assert scores.shape == (100 - 21 + 1,)


def test_roc_perfect_separation() -> None:
    fpr, tpr, area = roc_auc([5, 4, 3, -1, -2], [True, True, True, False, False])
    assert area == pytest.approx(1.0)
    assert fpr[0] == 0.0
    assert tpr[-1] == 1.0


def test_roc_known_partial_area() -> None:
    fpr, tpr, area = roc_auc([1, 2, 3, 4], [False, True, False, True])
    assert area == pytest.approx(0.75)


def test_roc_curve_requires_both_classes() -> None:
    with pytest.raises(ValueError):
        roc_curve([1, 2, 3], [True, True, True])


def test_auc_score() -> None:
    assert auc_score([0, 1], [0, 1]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        auc_score([0, 1], [0])


def test_synthetic_detection_experiment() -> None:
    result = synthetic_detection_experiment(n_trials=200, seed=0)
    assert result["auc"] > 0.9
    assert result["example_delay"] == result["true_delay"]
    assert result["tpr"].shape == result["fpr"].shape


def test_binary_lda_detection() -> None:
    rng = np.random.default_rng(0)
    X_negative = rng.normal(0.0, 1.0, size=(200, 5))
    X_positive = rng.normal(2.5, 1.0, size=(200, 5))
    X_train = np.vstack([X_negative[:100], X_positive[:100]])
    y_train = np.repeat([2, 1], 100)
    X_test = np.vstack([X_negative[100:], X_positive[100:]])
    y_test = np.repeat([2, 1], 100)
    _, _, _, _, area = binary_lda_detection(X_train, y_train, X_test, y_test)
    assert area > 0.9


def test_detection_input_validation() -> None:
    with pytest.raises(ValueError):
        matched_filter([1, 2, 3], [1, 2, 3, 4])
    with pytest.raises(ValueError):
        matched_filter([1, 2, 3], [1, 1, 1])
    with pytest.raises(ValueError):
        synthetic_detection_experiment(n_trials=3)
    with pytest.raises(ValueError):
        synthetic_detection_experiment(delay=999)

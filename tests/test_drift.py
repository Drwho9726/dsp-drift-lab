import numpy as np
import pytest

from dsp_drift_lab.data import Batch
from dsp_drift_lab.drift import (
    apply_affine,
    apply_offsets,
    baseline_offsets,
    class_means,
    evaluate_drift,
    mean_class_shift,
    regression_affine,
    select_calibration,
)


def test_select_calibration_is_deterministic_and_disjoint() -> None:
    y = np.array([1] * 10 + [2] * 10)
    split = select_calibration(y, n_per_class=3)
    assert split.calibration.tolist() == [0, 1, 2, 10, 11, 12]
    assert split.test.tolist() == [3, 4, 5, 6, 7, 8, 9, 13, 14, 15, 16, 17, 18, 19]
    assert set(split.calibration).isdisjoint(set(split.test))


def test_baseline_offsets_remove_additive_drift() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(30, 4))
    batch = reference + 3.5
    offsets = baseline_offsets(reference, batch)
    corrected = apply_offsets(batch, offsets)
    assert np.allclose(offsets, 3.5)
    assert np.allclose(corrected.mean(axis=0), reference.mean(axis=0), atol=1e-12)


def test_regression_affine_recovers_known_map() -> None:
    rng = np.random.default_rng(1)
    ref_means = np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])
    X_ref = np.vstack(
        [
            ref_means[0] + rng.normal(0.0, 1e-4, (50, 3)),
            ref_means[1] + rng.normal(0.0, 1e-4, (50, 3)),
        ]
    )
    y = np.repeat([1, 2], 50)
    slopes_true = np.array([2.0, 0.5, 3.0])
    intercepts_true = np.array([1.0, -2.0, 0.5])
    X_batch = (X_ref - intercepts_true) / slopes_true
    slopes, intercepts = regression_affine(X_ref, y, X_batch, y)
    assert np.allclose(slopes, slopes_true, atol=1e-2)
    assert np.allclose(intercepts, intercepts_true, atol=1e-2)
    corrected = apply_affine(X_batch, slopes, intercepts)
    assert np.allclose(class_means(corrected, y)[1], class_means(X_ref, y)[1], atol=1e-2)


def test_mean_class_shift() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 3))
    y = np.repeat([1, 2], 20)
    shifted = X + 1.0
    value = mean_class_shift(X, y, shifted, y)
    assert value == pytest.approx(np.sqrt(3.0), rel=1e-6)


def _synthetic_drift_batches():
    rng = np.random.default_rng(3)
    class_means = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 0.0, 0.0, 4.0],
            [4.0, 4.0, 0.0, 0.0],
        ]
    )
    labels = np.repeat([1, 2, 3, 4, 5, 6], 40)
    X_ref = np.vstack(
        [class_means[index] + rng.normal(0.0, 0.4, (40, 4)) for index in range(6)]
    )
    scales = np.array([2.0, 0.5, 3.0, 1.0])
    offsets = np.array([2.5, -1.0, 0.5, 1.5])
    X_batch = X_ref * scales + offsets + rng.normal(0.0, 0.2, X_ref.shape)
    reference = Batch(batch_id=1, X=X_ref, y=labels, aux=np.zeros_like(labels, dtype=float))
    drifted = Batch(batch_id=2, X=X_batch, y=labels, aux=np.zeros_like(labels, dtype=float))
    return reference, drifted


def test_evaluate_drift_requires_two_batches() -> None:
    reference, _ = _synthetic_drift_batches()
    with pytest.raises(ValueError):
        evaluate_drift([reference])


def test_regression_improves_drifted_accuracy() -> None:
    reference, drifted = _synthetic_drift_batches()
    rows, summary = evaluate_drift([reference, drifted], n_per_class=10, shrinkage=0.05)
    assert len(rows) == 2
    later = rows[1]
    assert later["regression_accuracy"] > later["raw_accuracy"] + 0.1
    assert summary["mean_regression_accuracy"] > summary["mean_raw_accuracy"] + 0.1
    assert later["class_shift_after"] < later["class_shift_before"]

import numpy as np
import pytest

from dsp_drift_lab.filters import (
    evaluate_filters,
    evaluate_real_trace,
    kalman_filter_1d,
    median_filter,
    moving_average,
    rmse,
    roughness,
    synthetic_signal,
)


def test_moving_average_preserves_constant() -> None:
    signal = np.full(50, 3.5)
    filtered = moving_average(signal, 11)
    assert filtered.shape == signal.shape
    assert np.allclose(filtered, 3.5)


def test_median_removes_single_impulse() -> None:
    signal = np.zeros(21)
    signal[10] = 10.0
    filtered = median_filter(signal, 5)
    assert filtered.shape == signal.shape
    assert abs(filtered[10]) < 1e-12
    assert np.allclose(np.delete(filtered, 10), 0.0)


def test_kalman_converges_to_constant() -> None:
    rng = np.random.default_rng(0)
    signal = 5.0 + rng.normal(0.0, 0.5, size=500)
    filtered = kalman_filter_1d(signal, process_var=1e-4, measurement_var=0.25)
    assert filtered.shape == signal.shape
    assert filtered[-1] == pytest.approx(5.0, abs=0.1)


def test_rmse_and_roughness() -> None:
    assert rmse([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)
    assert rmse([0, 0], [1, 1]) == pytest.approx(1.0)
    assert roughness([1, 1, 1, 1]) == pytest.approx(0.0)
    assert roughness([0, 1, 0, 1]) > 0.0


def test_synthetic_signal_shape() -> None:
    clean, noisy = synthetic_signal(256, noise_std=0.1, seed=1)
    assert clean.shape == noisy.shape == (256,)
    assert not np.allclose(clean, noisy)


def test_filter_comparison_improves_rmse() -> None:
    clean, noisy = synthetic_signal(1200, noise_std=0.2, seed=0)
    rows = evaluate_filters(clean, noisy)
    raw = next(row for row in rows if row["method"] == "none")
    filtered = [row for row in rows if row["method"] != "none"]
    # Moving-average and median settings always help on this trace; the
    # heavily over-damped Kalman setting is allowed to be worse than no filter.
    for row in filtered:
        if row["method"] in {"moving_average", "median"}:
            assert row["rmse"] < raw["rmse"]
    assert any(row["method"] == "kalman" and row["rmse"] < raw["rmse"] for row in filtered)
    assert min(row["rmse"] for row in filtered) < 0.8 * raw["rmse"]


def test_real_trace_metrics() -> None:
    clean, noisy = synthetic_signal(600, noise_std=0.2, seed=2)
    rows = evaluate_real_trace(noisy, window=11)
    assert len(rows) == 4
    assert all(row["roughness_ratio"] <= 1.05 for row in rows)
    assert all(row["correlation_with_raw"] > 0.9 for row in rows)
    assert rows[0]["method"] == "none"


def test_filter_input_validation() -> None:
    with pytest.raises(ValueError):
        moving_average([], 3)
    with pytest.raises(ValueError):
        moving_average([1, 2, 3], 0)
    with pytest.raises(ValueError):
        median_filter([1, 2, 3], 2)
    with pytest.raises(ValueError):
        kalman_filter_1d([1, 2, 3], 0.0, 1.0)
    with pytest.raises(ValueError):
        kalman_filter_1d([1, 2, 3], 1.0, -1.0)
    with pytest.raises(ValueError):
        synthetic_signal(10)
    with pytest.raises(ValueError):
        evaluate_real_trace([1, 2, 3], window=4)

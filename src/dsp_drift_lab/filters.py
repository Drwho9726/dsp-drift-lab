"""1-D smoothing filters and reproducible filter-comparison experiments.

Three filters are implemented:

- moving average (linear, low-pass);
- median filter (non-linear, edge-preserving);
- scalar Kalman filter (model-based, recursive).

The synthetic experiment has a known clean signal, so the error is measurable.
The real-data experiment uses a feature trace from the UCI dataset; because the
clean signal is unknown there, it reports roughness reduction and correlation
with the raw trace instead of an RMSE.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np


def _as_1d(signal: Iterable[float], name: str = "signal") -> np.ndarray:
    values = np.asarray(list(signal), dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError(f"{name} must not be empty")
    return values


def moving_average(signal: Iterable[float], window: int) -> np.ndarray:
    """Centered moving average with reflect padding."""

    values = _as_1d(signal)
    if window < 1:
        raise ValueError("window must be >= 1")
    if window == 1:
        return values.copy()
    left = (window - 1) // 2
    right = window - 1 - left
    padded = np.pad(values, (left, right), mode="reflect")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(padded, kernel, mode="valid")


def median_filter(signal: Iterable[float], window: int) -> np.ndarray:
    """Centered sliding median with reflect padding."""

    values = _as_1d(signal)
    if window < 1:
        raise ValueError("window must be >= 1")
    if window == 1:
        return values.copy()
    if window % 2 == 0:
        raise ValueError("median window must be odd")
    left = (window - 1) // 2
    right = window - 1 - left
    padded = np.pad(values, (left, right), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.median(windows, axis=-1)


def kalman_filter_1d(
    signal: Iterable[float],
    process_var: float,
    measurement_var: float,
    initial_state: float | None = None,
    initial_covariance: float = 1.0,
) -> np.ndarray:
    """Scalar Kalman filter with a constant-state random-walk model.

    ``process_var`` controls how fast the state may drift; ``measurement_var``
    is the assumed observation noise variance.  Both must be positive.
    """

    values = _as_1d(signal)
    if process_var <= 0.0:
        raise ValueError("process_var must be positive")
    if measurement_var <= 0.0:
        raise ValueError("measurement_var must be positive")
    if initial_covariance <= 0.0:
        raise ValueError("initial_covariance must be positive")

    state = float(values[0]) if initial_state is None else float(initial_state)
    covariance = float(initial_covariance)
    output = np.empty(values.size, dtype=float)
    for index, measurement in enumerate(values):
        predicted_covariance = covariance + process_var
        gain = predicted_covariance / (predicted_covariance + measurement_var)
        state = state + gain * (float(measurement) - state)
        covariance = (1.0 - gain) * predicted_covariance
        output[index] = state
    return output


def synthetic_signal(
    n_samples: int = 1200, noise_std: float = 0.2, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(clean, noisy)`` with steps and two sinusoidal components."""

    if n_samples < 32:
        raise ValueError("n_samples must be >= 32")
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")
    t = np.arange(n_samples, dtype=float)
    clean = 0.6 * np.sin(2.0 * np.pi * t / 300.0) + 0.3 * np.sin(2.0 * np.pi * t / 90.0)
    clean[400:700] += 0.8
    clean[700:] -= 0.4
    rng = np.random.default_rng(seed)
    noisy = clean + rng.normal(0.0, noise_std, size=n_samples)
    return clean, noisy


def rmse(reference: Iterable[float], estimate: Iterable[float]) -> float:
    """Root-mean-square error between two equal-length signals."""

    ref = _as_1d(reference, "reference")
    est = _as_1d(estimate, "estimate")
    if ref.size != est.size:
        raise ValueError("reference and estimate must have the same length")
    return float(np.sqrt(np.mean((ref - est) ** 2)))


def roughness(signal: Iterable[float]) -> float:
    """Standard deviation of the first difference (a simple noise proxy)."""

    values = _as_1d(signal)
    if values.size < 2:
        return 0.0
    return float(np.std(np.diff(values)))


def evaluate_filters(clean: Iterable[float], noisy: Iterable[float]) -> List[Dict[str, object]]:
    """Compare no filtering, moving average, median and Kalman on known truth."""

    clean_values = _as_1d(clean, "clean")
    noisy_values = _as_1d(noisy, "noisy")
    if clean_values.size != noisy_values.size:
        raise ValueError("clean and noisy must have the same length")

    rows: List[Dict[str, object]] = []

    def add(method: str, parameter: str, estimate: np.ndarray) -> None:
        rows.append(
            {
                "method": method,
                "parameter": parameter,
                "rmse": rmse(clean_values, estimate),
                "mae": float(np.mean(np.abs(clean_values - estimate))),
                "correlation": float(np.corrcoef(clean_values, estimate)[0, 1]),
            }
        )

    add("none", "-", noisy_values)
    for window in (5, 11, 21):
        add("moving_average", f"window={window}", moving_average(noisy_values, window))
    for window in (5, 11, 21):
        add("median", f"window={window}", median_filter(noisy_values, window))
    for process_var in (1e-4, 1e-3, 1e-2):
        add(
            "kalman",
            f"q={process_var:g},r=0.04",
            kalman_filter_1d(noisy_values, process_var, 0.04),
        )
    return rows


def evaluate_real_trace(
    signal: Iterable[float], window: int = 11, process_var: float = 1e-3
) -> List[Dict[str, object]]:
    """Apply the filters to a real trace without a known clean reference.

    Reports roughness reduction and correlation with the raw trace.  These are
    descriptive metrics, not accuracy claims.
    """

    values = _as_1d(signal)
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    raw_roughness = roughness(values)
    if raw_roughness == 0.0:
        raise ValueError("the input trace is constant")

    estimates = {
        "none": values.copy(),
        f"moving_average(window={window})": moving_average(values, window),
        f"median(window={window})": median_filter(values, window),
        f"kalman(q={process_var:g},r=0.04)": kalman_filter_1d(values, process_var, 0.04),
    }
    rows: List[Dict[str, object]] = []
    for method, estimate in estimates.items():
        rows.append(
            {
                "method": method,
                "roughness_ratio": roughness(estimate) / raw_roughness,
                "correlation_with_raw": float(np.corrcoef(values, estimate)[0, 1]),
            }
        )
    return rows

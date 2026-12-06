#!/usr/bin/env python3
"""Minimal synthetic example for dsp-drift-lab.

Run after ``python -m pip install -e .``:

    python examples/quickstart.py
"""

from __future__ import annotations

from dsp_drift_lab import (
    evaluate_filters,
    synthetic_detection_experiment,
    synthetic_signal,
)


def main() -> None:
    clean, noisy = synthetic_signal(n_samples=1200, noise_std=0.2, seed=0)
    rows = evaluate_filters(clean, noisy)
    raw = next(row for row in rows if row["method"] == "none")
    best = min((row for row in rows if row["method"] != "none"), key=lambda row: row["rmse"])
    print("synthetic filter comparison")
    print(f"  raw RMSE              = {raw['rmse']:.4f}")
    print(f"  best {best['method']:<14} = {best['rmse']:.4f} ({best['parameter']})")

    detection = synthetic_detection_experiment(n_trials=200, seed=0)
    print("\nsynthetic matched-filter detection")
    print(f"  AUC           = {detection['auc']:.4f}")
    print(f"  delay estimate = {detection['example_delay']} (true {detection['true_delay']})")
    print("\nFor real UCI data: python scripts/download_data.py && python scripts/run_all.py")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run synthetic and (if available) real-data experiments.

Usage
-----
    python scripts/run_all.py --synthetic   # no dataset needed (CI)
    python scripts/run_all.py               # requires scripts/download_data.py

The real-data path uses the UCI Gas Sensor Array Drift dataset locally; the raw
files stay under ``data/raw/`` and are never copied into ``results/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from dsp_drift_lab import (
    binary_lda_detection,
    dataset_summary,
    evaluate_drift,
    evaluate_filters,
    evaluate_real_trace,
    load_batches,
    select_calibration,
    synthetic_detection_experiment,
    synthetic_signal,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEFAULT_DATA_DIR = ROOT / "data" / "raw"

DATASET_NAME = "UCI Gas Sensor Array Drift Dataset"
DATASET_CITATION = (
    'A. Vergara, "Gas Sensor Array Drift Dataset", UCI Machine Learning Repository, '
    "2012. DOI: 10.24432/C5RP6W."
)
DATASET_LICENSE = (
    "Research use only; commercial use is explicitly excluded by the dataset provider. "
    "The raw files are not redistributed by this repository."
)


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def fmt(value: object, digits: int = 6) -> str:
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "nan"
        return f"{float(value):.{digits}f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="run synthetic experiments only")
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="raw batch*.dat directory"
    )
    parser.add_argument("--n-per-class", type=int, default=20, help="calibration samples per class")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "project": "dsp-drift-lab",
        "version": "0.1.0",
        "model_level": "analytical/simulated (synthetic) + real public dataset"
        if not args.synthetic
        else "analytical/simulated (synthetic only)",
        "raw_data_redistributed": False,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "dataset": None,
        "synthetic": {},
        "real": None,
    }

    # ------------------------------------------------------------------
    # Synthetic experiments (always run, no dataset required)
    # ------------------------------------------------------------------
    clean, noisy = synthetic_signal(n_samples=1200, noise_std=0.2, seed=0)
    filter_rows = evaluate_filters(clean, noisy)
    write_csv(
        RESULTS / "synthetic_filter_comparison.csv",
        ["method", "parameter", "rmse", "mae", "correlation"],
        (
            (
                row["method"],
                row["parameter"],
                fmt(row["rmse"]),
                fmt(row["mae"]),
                fmt(row["correlation"]),
            )
            for row in filter_rows
        ),
    )
    raw_filter = next(row for row in filter_rows if row["method"] == "none")
    best_filter = min(
        (row for row in filter_rows if row["method"] != "none"), key=lambda row: row["rmse"]
    )

    detection = synthetic_detection_experiment(n_trials=200, seed=0)
    write_csv(
        RESULTS / "synthetic_detection_roc.csv",
        ["fpr", "tpr"],
        ((fmt(fpr), fmt(tpr)) for fpr, tpr in zip(detection["fpr"], detection["tpr"])),
    )
    summary["synthetic"] = {
        "filters": {
            "raw_rmse": raw_filter["rmse"],
            "best_method": best_filter["method"],
            "best_parameter": best_filter["parameter"],
            "best_rmse": best_filter["rmse"],
            "rmse_reduction_fraction": 1.0 - best_filter["rmse"] / raw_filter["rmse"],
        },
        "detection": {
            "auc": detection["auc"],
            "true_delay": detection["true_delay"],
            "estimated_delay": detection["example_delay"],
            "noise_std": detection["noise_std"],
            "template_length": detection["template_length"],
        },
    }

    # ------------------------------------------------------------------
    # Real UCI data (optional)
    # ------------------------------------------------------------------
    if not args.synthetic:
        try:
            batches = load_batches(args.data_dir)
        except FileNotFoundError as exc:
            print(f"error: {exc}", flush=True)
            print("run `python scripts/download_data.py` first, or use --synthetic", flush=True)
            return 2

        dataset_info = dataset_summary(batches)
        (RESULTS / "dataset_summary.json").write_text(
            json.dumps(
                {
                    "name": DATASET_NAME,
                    "citation": DATASET_CITATION,
                    "license": DATASET_LICENSE,
                    "source_url": "https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset",
                    "summary": dataset_info,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        summary["dataset"] = {
            "name": DATASET_NAME,
            "citation": DATASET_CITATION,
            "license": DATASET_LICENSE,
            "batches": dataset_info["batches"],
            "total_samples": dataset_info["total_samples"],
            "features": dataset_info["features"],
        }

        first_batch = batches[0]
        trace = first_batch.X[:600, 0]
        real_filter_rows = evaluate_real_trace(trace, window=11, process_var=1e-3)
        write_csv(
            RESULTS / "real_filter_trace.csv",
            ["method", "roughness_ratio", "correlation_with_raw"],
            (
                (row["method"], fmt(row["roughness_ratio"]), fmt(row["correlation_with_raw"]))
                for row in real_filter_rows
            ),
        )

        drift_rows, drift_summary = evaluate_drift(
            batches, n_per_class=args.n_per_class, shrinkage=0.1
        )
        write_csv(
            RESULTS / "drift_accuracy.csv",
            [
                "batch",
                "n_calibration",
                "n_test",
                "raw_accuracy",
                "baseline_accuracy",
                "regression_accuracy",
                "class_shift_before",
                "class_shift_after",
            ],
            (
                (
                    fmt(row["batch"]),
                    fmt(row["n_calibration"]),
                    fmt(row["n_test"]),
                    fmt(row["raw_accuracy"]),
                    fmt(row["baseline_accuracy"]),
                    fmt(row["regression_accuracy"]),
                    fmt(row["class_shift_before"]),
                    fmt(row["class_shift_after"]),
                )
                for row in drift_rows
            ),
        )

        reference = batches[0]
        last = batches[-1]
        last_split = select_calibration(last.y, args.n_per_class)
        _, _, detection_fpr, detection_tpr, detection_auc = binary_lda_detection(
            reference.X,
            reference.y,
            last.X[last_split.test],
            last.y[last_split.test],
            positive=1,
            negative=2,
            shrinkage=0.1,
        )
        write_csv(
            RESULTS / "real_detection_roc.csv",
            ["fpr", "tpr"],
            ((fmt(fpr), fmt(tpr)) for fpr, tpr in zip(detection_fpr, detection_tpr)),
        )

        summary["real"] = {
            "batches_loaded": [batch.batch_id for batch in batches],
            "filter_trace": {
                "batch": first_batch.batch_id,
                "feature_index": 0,
                "samples": int(trace.size),
                "rows": real_filter_rows,
            },
            "drift": {
                "n_per_class": args.n_per_class,
                "rows": drift_rows,
                "summary": drift_summary,
            },
            "detection": {
                "train_batch": reference.batch_id,
                "test_batch": last.batch_id,
                "positive_class": 1,
                "negative_class": 2,
                "auc": detection_auc,
            },
        }

    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("dsp-drift-lab v0.1.0")
    print(
        f"environment: Python {summary['environment']['python']}, "
        f"NumPy {summary['environment']['numpy']}"
    )
    print()
    print("synthetic filter comparison")
    print(f"  raw RMSE       = {raw_filter['rmse']:.4f}")
    print(f"  best {best_filter['method']:<14} = {best_filter['rmse']:.4f} "
          f"({best_filter['parameter']})")
    reduction = summary["synthetic"]["filters"]["rmse_reduction_fraction"] * 100.0
    print(f"  RMSE reduction = {reduction:.1f}%")
    print()
    print("synthetic matched-filter detection")
    print(f"  AUC = {detection['auc']:.4f}; delay estimate {detection['example_delay']} "
          f"(true {detection['true_delay']})")
    if summary["real"] is not None:
        drift = summary["real"]["drift"]["summary"]
        print()
        print("real UCI drift experiment")
        print(f"  batches = {len(summary['real']['batches_loaded'])}, "
              f"samples = {summary['dataset']['total_samples']}")
        print(f"  mean accuracy raw        = {drift['mean_raw_accuracy']:.3f}")
        print(f"  mean accuracy baseline   = {drift['mean_baseline_accuracy']:.3f}")
        print(f"  mean accuracy regression = {drift['mean_regression_accuracy']:.3f}")
        print(f"  class shift {drift['mean_shift_before']:.3f} -> {drift['mean_shift_after']:.3f}")
        print()
        print("real binary detection (class 1 vs 2, batch 1 -> last batch)")
        print(f"  AUC = {summary['real']['detection']['auc']:.3f}")
    else:
        print()
        print("real UCI experiments skipped (--synthetic)")
    print()
    print(f"wrote results to {RESULTS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

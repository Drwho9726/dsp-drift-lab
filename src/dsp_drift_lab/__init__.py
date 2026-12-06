"""Signal-processing experiments on the UCI Gas Sensor Array Drift dataset."""

from .classifiers import ShrinkageLDA, Standardizer, accuracy, train_reference_classifier
from .data import (
    CLASSES,
    N_FEATURES,
    Batch,
    batch_number,
    dataset_summary,
    load_batch_file,
    load_batches,
    parse_dat_line,
)
from .detection import (
    auc_score,
    binary_lda_detection,
    detect_delay,
    matched_filter,
    roc_auc,
    roc_curve,
    synthetic_detection_experiment,
)
from .drift import (
    CalibrationSplit,
    apply_affine,
    apply_offsets,
    baseline_offsets,
    class_means,
    evaluate_drift,
    mean_class_shift,
    regression_affine,
    select_calibration,
)
from .filters import (
    evaluate_filters,
    evaluate_real_trace,
    kalman_filter_1d,
    median_filter,
    moving_average,
    rmse,
    roughness,
    synthetic_signal,
)

__all__ = [
    "Batch",
    "CLASSES",
    "CalibrationSplit",
    "N_FEATURES",
    "ShrinkageLDA",
    "Standardizer",
    "accuracy",
    "apply_affine",
    "apply_offsets",
    "auc_score",
    "baseline_offsets",
    "batch_number",
    "binary_lda_detection",
    "class_means",
    "dataset_summary",
    "detect_delay",
    "evaluate_drift",
    "evaluate_filters",
    "evaluate_real_trace",
    "kalman_filter_1d",
    "load_batch_file",
    "load_batches",
    "matched_filter",
    "mean_class_shift",
    "median_filter",
    "moving_average",
    "parse_dat_line",
    "regression_affine",
    "rmse",
    "roc_auc",
    "roc_curve",
    "roughness",
    "select_calibration",
    "synthetic_detection_experiment",
    "synthetic_signal",
    "train_reference_classifier",
]

__version__ = "0.1.0"

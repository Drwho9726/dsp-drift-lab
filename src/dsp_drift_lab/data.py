"""Load the UCI Gas Sensor Array Drift dataset.

The dataset is *not* redistributed with this repository.  Download it from the
UCI Machine Learning Repository with ``python scripts/download_data.py``; the
files are placed under ``data/raw/`` and ignored by git.

Dataset
-------
A. Vergara, "Gas Sensor Array Drift Dataset", UCI Machine Learning Repository,
2012.  DOI: 10.24432/C5RP6W.  Research use only; commercial use is excluded.
The archive contains 13,910 measurements from 16 chemical sensors exposed to
six gases over 36 months, split into ten ``batch*.dat`` files.

File format
-----------
Each non-empty line starts with ``class;aux`` followed by 128 sparse
``index:value`` tokens, for example::

    1;10.000000 1:15596.162100 2:1.868245 ... 128:...

``class`` is the gas label (1..6); ``aux`` is an auxiliary numeric field in the
published files (often a concentration-like value) and is stored separately.
The parser also accepts a dense fallback for synthetic fixtures.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

N_FEATURES = 128
CLASSES = (1, 2, 3, 4, 5, 6)
_BATCH_RE = re.compile(r"batch[_-]?(\d+)\.dat$", re.IGNORECASE)


@dataclass(frozen=True)
class Batch:
    """One measurement batch."""

    batch_id: int
    X: np.ndarray  # shape (n_samples, 128)
    y: np.ndarray  # shape (n_samples,), values in CLASSES
    aux: np.ndarray  # shape (n_samples,), auxiliary field after ';'


def _parse_head(head: str) -> Tuple[int, float]:
    parts = head.split(";")
    try:
        label = int(float(parts[0]))
    except ValueError as exc:
        raise ValueError(f"invalid class token {head!r}") from exc
    aux = math.nan
    if len(parts) > 1 and parts[1].strip():
        try:
            aux = float(parts[1])
        except ValueError:
            aux = math.nan
    return label, aux


def parse_dat_line(
    line: str, n_features: int = N_FEATURES
) -> Optional[Tuple[np.ndarray, int, float]]:
    """Parse one dataset line.

    Returns ``(features, class_id, aux)`` or ``None`` for blank/comment lines.
    Raises ``ValueError`` if the feature vector is incomplete or malformed.
    """

    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    tokens = stripped.split()
    label, aux = _parse_head(tokens[0])
    feature_tokens = tokens[1:]

    if any(":" in token for token in feature_tokens):
        features = np.full(n_features, np.nan, dtype=float)
        for token in feature_tokens:
            if ":" not in token:
                raise ValueError(f"unexpected non-sparse token {token!r}")
            index_text, value_text = token.split(":", 1)
            index = int(index_text)
            if not 1 <= index <= n_features:
                raise ValueError(f"feature index {index} outside 1..{n_features}")
            features[index - 1] = float(value_text)
        if np.isnan(features).any():
            missing = int(np.isnan(features).sum())
            raise ValueError(f"incomplete feature vector ({missing} missing values)")
    else:
        values = [float(token) for token in feature_tokens]
        if len(values) == n_features:
            features = np.asarray(values, dtype=float)
        elif len(values) == n_features - 1:
            head_parts = tokens[0].split(";")
            if len(head_parts) < 2:
                raise ValueError("dense line is one value short and has no head value")
            features = np.asarray([float(head_parts[1])] + values, dtype=float)
        else:
            raise ValueError(
                f"dense line has {len(values)} feature values, expected {n_features}"
            )
    return features, label, aux


def batch_number(path: Path) -> int:
    """Extract the numeric batch id from a filename such as ``batch3.dat``."""

    match = _BATCH_RE.search(path.name)
    if not match:
        raise ValueError(f"cannot determine batch number from {path.name!r}")
    return int(match.group(1))


def load_batch_file(path: Path, n_features: int = N_FEATURES) -> Batch:
    """Load one ``batch*.dat`` file into arrays."""

    features: List[np.ndarray] = []
    labels: List[int] = []
    aux_values: List[float] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                parsed = parse_dat_line(line, n_features=n_features)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
            if parsed is None:
                continue
            vector, label, aux = parsed
            features.append(vector)
            labels.append(label)
            aux_values.append(aux)
    if not features:
        raise ValueError(f"{path.name} contains no measurement lines")
    X = np.vstack(features)
    y = np.asarray(labels, dtype=int)
    aux = np.asarray(aux_values, dtype=float)
    if not np.all(np.isin(y, CLASSES)):
        unknown = sorted(set(int(value) for value in np.unique(y) if value not in CLASSES))
        raise ValueError(f"{path.name} contains unknown class labels: {unknown}")
    return Batch(batch_id=batch_number(path), X=X, y=y, aux=aux)


def load_batches(data_dir: Path) -> List[Batch]:
    """Load all ``batch*.dat`` files under ``data_dir``, sorted by batch id."""

    data_dir = Path(data_dir)
    paths = sorted(data_dir.rglob("batch*.dat"), key=batch_number)
    if not paths:
        raise FileNotFoundError(
            f"no batch*.dat files under {data_dir}; run scripts/download_data.py first"
        )
    batches = [load_batch_file(path) for path in paths]
    ids = [batch.batch_id for batch in batches]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate batch ids: {ids}")
    return batches


def dataset_summary(batches: Sequence[Batch]) -> dict:
    """Return non-personal summary statistics for the loaded dataset."""

    if not batches:
        raise ValueError("at least one batch is required")
    per_batch = []
    for batch in batches:
        counts = {str(cls): int((batch.y == cls).sum()) for cls in CLASSES}
        per_batch.append(
            {
                "batch": batch.batch_id,
                "samples": int(batch.X.shape[0]),
                "class_counts": counts,
            }
        )
    return {
        "batches": len(batches),
        "total_samples": int(sum(batch.X.shape[0] for batch in batches)),
        "features": int(batches[0].X.shape[1]),
        "classes": list(CLASSES),
        "per_batch": per_batch,
    }

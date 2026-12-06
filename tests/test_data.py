from pathlib import Path

import numpy as np
import pytest

from dsp_drift_lab.data import (
    N_FEATURES,
    batch_number,
    dataset_summary,
    load_batch_file,
    load_batches,
    parse_dat_line,
)


def _sparse_line(label: int, aux: float = 10.0, n_features: int = N_FEATURES) -> str:
    features = " ".join(f"{index}:{index * 0.5}" for index in range(1, n_features + 1))
    return f"{label};{aux} {features}"


def test_parse_sparse_line() -> None:
    parsed = parse_dat_line(_sparse_line(3, 12.5))
    assert parsed is not None
    features, label, aux = parsed
    assert features.shape == (N_FEATURES,)
    assert label == 3
    assert aux == pytest.approx(12.5)
    assert features[0] == pytest.approx(0.5)
    assert features[-1] == pytest.approx(64.0)


def test_parse_dense_line() -> None:
    values = " ".join(str(index) for index in range(1, N_FEATURES + 1))
    parsed = parse_dat_line(f"2 {values}")
    assert parsed is not None
    features, label, aux = parsed
    assert label == 2
    assert np.isnan(aux)
    assert features.shape == (N_FEATURES,)
    assert features[0] == pytest.approx(1.0)


def test_blank_and_comment_lines() -> None:
    assert parse_dat_line("") is None
    assert parse_dat_line("   ") is None
    assert parse_dat_line("# header") is None


def test_incomplete_feature_vector_raises() -> None:
    line = "1;0 " + " ".join(f"{index}:1.0" for index in range(1, N_FEATURES))
    with pytest.raises(ValueError, match="incomplete"):
        parse_dat_line(line)


def test_out_of_range_index_raises() -> None:
    line = "1;0 " + " ".join(f"{index}:1.0" for index in range(1, N_FEATURES + 1))
    line += f" {N_FEATURES + 1}:2.0"
    with pytest.raises(ValueError, match="outside"):
        parse_dat_line(line)


def test_batch_number() -> None:
    assert batch_number(Path("batch1.dat")) == 1
    assert batch_number(Path("data/BATCH10.dat")) == 10
    with pytest.raises(ValueError):
        batch_number(Path("measurements.dat"))


def test_load_batch_file(tmp_path: Path) -> None:
    path = tmp_path / "batch1.dat"
    path.write_text(_sparse_line(1) + "\n" + _sparse_line(2) + "\n", encoding="utf-8")
    batch = load_batch_file(path)
    assert batch.batch_id == 1
    assert batch.X.shape == (2, N_FEATURES)
    assert list(batch.y) == [1, 2]
    assert np.allclose(batch.X[0], batch.X[1])


def test_load_batches_sorted(tmp_path: Path) -> None:
    (tmp_path / "batch2.dat").write_text(_sparse_line(2) + "\n", encoding="utf-8")
    (tmp_path / "batch1.dat").write_text(_sparse_line(1) + "\n", encoding="utf-8")
    batches = load_batches(tmp_path)
    assert [batch.batch_id for batch in batches] == [1, 2]


def test_load_batches_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_batches(tmp_path)


def test_unknown_class_raises(tmp_path: Path) -> None:
    path = tmp_path / "batch1.dat"
    path.write_text(_sparse_line(9) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown class"):
        load_batch_file(path)


def test_dataset_summary(tmp_path: Path) -> None:
    path = tmp_path / "batch1.dat"
    path.write_text(_sparse_line(1) + "\n" + _sparse_line(2) + "\n", encoding="utf-8")
    batch = load_batch_file(path)
    summary = dataset_summary([batch])
    assert summary["batches"] == 1
    assert summary["total_samples"] == 2
    assert summary["features"] == N_FEATURES
    assert summary["per_batch"][0]["class_counts"]["1"] == 1

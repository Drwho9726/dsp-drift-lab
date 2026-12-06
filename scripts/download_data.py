#!/usr/bin/env python3
"""Download the UCI Gas Sensor Array Drift dataset.

The dataset is research-only and is **not** redistributed with this repository.
The raw files are written under ``data/raw/`` (git-ignored).

Dataset
-------
A. Vergara, "Gas Sensor Array Drift Dataset", UCI Machine Learning Repository,
2012. DOI: 10.24432/C5RP6W.
https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset

Usage
-----
    python scripts/download_data.py
    python scripts/download_data.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_URL = "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "data" / "raw"


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as handle:
        total = int(response.headers.get("Content-Length", "0"))
        received = 0
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            handle.write(chunk)
            received += len(chunk)
            if total:
                percent = 100.0 * received / total
                print(f"\r  {received / 1e6:7.2f} / {total / 1e6:7.2f} MB ({percent:5.1f}%)",
                      end="", flush=True)
            else:
                print(f"\r  {received / 1e6:7.2f} MB", end="", flush=True)
    print()


def _safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if destination_resolved not in target.parents and target != destination_resolved:
                raise ValueError(f"unsafe archive member: {member.filename!r}")
        handle.extractall(destination)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="dataset zip URL")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="raw data directory")
    parser.add_argument("--force", action="store_true", help="re-download even if files exist")
    args = parser.parse_args()

    existing = sorted(args.dest.rglob("batch*.dat"))
    if existing and not args.force:
        print(f"found {len(existing)} existing batch*.dat files under {args.dest}")
        print("use --force to re-download")
        return 0

    if args.force and args.dest.exists():
        for path in args.dest.iterdir():
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)

    archive = args.dest / "gas-sensor-array-drift.zip"
    _download(args.url, archive)
    checksum = _sha256(archive)
    print(f"sha256: {checksum}")
    (args.dest / "SHA256SUMS.txt").write_text(
        f"{checksum}  {archive.name}\n", encoding="utf-8"
    )

    print("extracting")
    _safe_extract(archive, args.dest)
    files = sorted(args.dest.rglob("batch*.dat"))
    if not files:
        print("error: the archive did not contain any batch*.dat files", file=sys.stderr)
        return 2
    print(f"found {len(files)} batch files:")
    for path in files:
        print(f"  {path.relative_to(args.dest)}  {path.stat().st_size / 1024:.0f} KiB")
    print()
    print("Dataset: A. Vergara, Gas Sensor Array Drift Dataset, UCI ML Repository, 2012.")
    print("DOI: 10.24432/C5RP6W")
    print("License: research use only; commercial use is excluded.")
    print("The raw files are git-ignored and must not be redistributed by this repository.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

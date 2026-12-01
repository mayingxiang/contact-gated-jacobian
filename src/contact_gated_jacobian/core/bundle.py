"""Per-protein method bundles and small table helpers.

A bundle is a dictionary saved with ``numpy.save(..., allow_pickle=True)`` at
``<results_root>/<slug>/<method>/<method>_data.npy`` with a ``results.json``
metadata file next to it. Keys used by the scorers:

``eigenvectors``     [L, k] sector read-out vectors (or ``precomputed_sectors``)
``eigenvalues``      [k]
``coupling``         [L, L] raw coupling before APC, where the method has one
``matrix``           [L, L] matrix that was eigendecomposed (or a contact graph)
``sequence``         sequence of the L rows
``canonical_sequence`` full reference sequence
``position_map``     [L] row index -> 0-based canonical position
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def bundle_path(results_root: Path, slug: str, method: str) -> Path:
    return Path(results_root) / slug / method / f"{method}_data.npy"


def load_bundle(results_root: Path, slug: str, method: str) -> dict[str, Any]:
    path = bundle_path(results_root, slug, method)
    if not path.exists():
        raise FileNotFoundError(f"Missing {method} bundle: {path}")
    data = np.load(path, allow_pickle=True).item()
    if "eigenvectors" not in data:
        raise ValueError(f"{path} has no eigenvectors key")
    return data


def save_bundle(method_dir: Path, method: str, bundle: dict, metadata: dict) -> None:
    method_dir = Path(method_dir)
    method_dir.mkdir(parents=True, exist_ok=True)
    np.save(method_dir / f"{method}_data.npy", bundle, allow_pickle=True)
    (method_dir / "results.json").write_text(json.dumps(metadata, indent=2) + "\n")


def position_map(bundle: dict[str, Any]) -> np.ndarray:
    """Row index -> canonical position as ``int64``; missing dict entries become -1."""
    rows = np.asarray(bundle["eigenvectors"]).shape[0]
    raw = bundle.get("position_map")
    if raw is None:
        raise ValueError("bundle has no position_map")
    if isinstance(raw, dict):
        return np.array([raw.get(str(i), raw.get(i, -1)) for i in range(rows)], dtype=np.int64)
    array = np.asarray(raw, dtype=np.int64)
    if array.shape[0] != rows:
        raise ValueError(f"position_map length {array.shape[0]} != eigenvectors length {rows}")
    return array


# --------------------------------------------------------------------------- tables

def read_csv(path: Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    """Write rows; columns are the union of keys in first-seen order unless given."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any) -> float | None:
    """Finite float or None (empty strings, booleans and non-finite values give None)."""
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return str(obj)


def metadata_by_slug(metasheet: Path) -> dict[str, dict[str, str]]:
    metasheet = Path(metasheet)
    if not metasheet.exists():
        return {}
    return {row["slug"]: row for row in read_csv(metasheet) if row.get("slug")}

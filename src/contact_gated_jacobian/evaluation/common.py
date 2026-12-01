"""Shared helpers for the evaluation axes: protein selection, sector extraction, grouping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..core.bundle import as_float, metadata_by_slug, read_csv
from ..core.readout import extract_sectors

EXPERIMENTAL_SOURCES = ("pdb_from_dataset_id", "uniprot_pdb")


def bundle_sectors(bundle: dict, n_sectors: int, threshold: float, dtype=np.float64) -> list[np.ndarray]:
    """Sectors of a bundle: ``precomputed_sectors`` if present, else the eigenvector read-out.

    The curated-site, structure, coevolution, contiguity and conduit axes cast the
    stored loadings to float64 before thresholding; the DMS axis uses the stored dtype
    (pass ``dtype=None``).
    """
    precomputed = bundle.get("precomputed_sectors")
    if precomputed is not None:
        return [np.asarray(s, dtype=np.int64) for s in precomputed]
    vectors = np.asarray(bundle["eigenvectors"]) if dtype is None else np.asarray(bundle["eigenvectors"], dtype=dtype)
    return extract_sectors(vectors, n_sectors=min(n_sectors, vectors.shape[1]), threshold_std=threshold)


def select_proteins(quality_rows: list[dict[str, str]], metasheet_rows: dict[str, dict[str, str]],
                    methods: list[str], source_filter: set[str], *, start: int = 0, limit: int = 0,
                    dataset_filter: str = "", require_structure: bool = True) -> list[dict[str, str]]:
    """Proteins from the structure-quality manifest with complete bundles for ``methods``.

    With ``require_structure`` only proteins with a usable deposited structure from
    ``source_filter`` are kept; without it a ready metasheet row is required instead.
    Ordered by (class, dataset).
    """
    wanted = {x.strip() for x in dataset_filter.split(",") if x.strip()}
    selected = []
    for row in quality_rows:
        if require_structure:
            if row.get("quality_status") != "usable" or row.get("structure_source") not in source_filter:
                continue
        if wanted and row.get("slug") not in wanted and row.get("dataset_id") not in wanted:
            continue
        meta = metasheet_rows.get(row.get("slug", ""), {})
        if not meta and not require_structure:
            continue
        if meta:
            if meta.get("manifest_status") != "ready":
                continue
            if any(meta.get(f"{method}_status") != "complete" for method in methods):
                continue
        merged = dict(row)
        for key, value in meta.items():
            merged.setdefault(key, value)
        merged["sample_class"] = meta.get("sample_class") or row.get("biological_class") or "unclassified"
        selected.append(merged)
    selected.sort(key=lambda r: (r.get("sample_class") or "unclassified", r.get("dataset_id") or r.get("slug") or ""))
    selected = selected[start:]
    return selected[:limit] if limit > 0 else selected


def load_selection(quality_manifest: Path, metasheet: Path, methods: list[str], source_filter: set[str],
                   **kwargs) -> list[dict[str, str]]:
    return select_proteins(read_csv(quality_manifest), metadata_by_slug(metasheet), methods,
                           source_filter, **kwargs)


def group_summary(rows: list[dict[str, Any]], group_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Mean, SD (ddof 1) and count of every numeric column per group."""
    skip = {"slug", "dataset_id", "method", "status", "structure_path", "mapping_method",
            "interpretation", "error"}
    numeric = sorted({k for row in rows for k, v in row.items()
                      if k not in skip and k not in group_keys and as_float(v) is not None})
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(k, "") for k in group_keys), []).append(row)
    out = []
    for key, members in sorted(groups.items()):
        row = dict(zip(group_keys, key))
        row["n_rows"] = len(members)
        row["n_samples"] = len({r.get("slug", "") for r in members if r.get("slug")})
        row["n_ok"] = sum(1 for r in members if r.get("status") == "ok")
        for column in numeric:
            values = [v for v in (as_float(r.get(column)) for r in members) if v is not None]
            if not values:
                continue
            arr = np.asarray(values, dtype=np.float64)
            row[f"{column}_mean"] = float(np.mean(arr))
            row[f"{column}_std"] = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            row[f"{column}_n"] = int(arr.size)
        out.append(row)
    return out


def class_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        c = row.get("sample_class") or "unclassified"
        counts[c] = counts.get(c, 0) + 1
    return dict(sorted(counts.items()))

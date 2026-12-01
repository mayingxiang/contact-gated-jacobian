"""Long-range coevolution axis (coev_z_long).

Within-sector mean of alignment MI with APC over residue pairs more than 12
positions apart, z-scored against 500 random residue sets of the same size.
The random sets for each (protein, method) come from ``rng_for(42, slug, method)``.
The alignment is the one stored in the protein's SCA bundle; no structure is needed.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from ..comparators.alignment_couplings import mutual_information_apc
from ..core.bundle import load_bundle, position_map, write_csv
from ..core.records import RunRecord
from ..core.seeds import rng_for
from .common import bundle_sectors, group_summary, load_selection

LONG_SEPARATION = 12
N_RANDOM = 500
SEED = 42
MAX_LENGTH = 1200


def _pair_means(mi: np.ndarray, rows: np.ndarray, positions: np.ndarray, long_sep: int):
    k = len(rows)
    if k < 2:
        return None, None, 0, 0
    ii, jj = np.triu_indices(k, k=1)
    values = mi[rows[ii], rows[jj]]
    long = np.abs(positions[ii] - positions[jj]) > long_sep
    return (float(np.mean(values)), float(np.mean(values[long])) if long.any() else None,
            int(values.size), int(long.sum()))


def _sector_z(mi, rows, positions, row_to_position, long_sep, n_random, rng) -> dict[str, Any]:
    length, k = mi.shape[0], len(rows)
    obs_all, obs_long, n_all, n_long = _pair_means(mi, rows, positions, long_sep)
    out: dict[str, Any] = {"sector_size": k, "n_pairs": n_all, "n_long_pairs": n_long,
                           "mean_mi_all": obs_all, "mean_mi_long": obs_long}
    if obs_all is None:
        return out
    null_all, null_long = np.empty(n_random), []
    for t in range(n_random):
        idx = rng.choice(length, size=k, replace=False)
        a, b, _, _ = _pair_means(mi, idx, row_to_position[idx], long_sep)
        null_all[t] = a if a is not None else np.nan
        if b is not None:
            null_long.append(b)
    finite = null_all[np.isfinite(null_all)]
    if finite.size > 1 and finite.std() > 0:
        out["coev_z_all"] = float((obs_all - finite.mean()) / finite.std())
    if obs_long is not None and len(null_long) > 1:
        nl = np.asarray(null_long)
        if nl.std() > 0:
            out["coev_z_long"] = float((obs_long - nl.mean()) / nl.std())
    return out


def score_method(bundle: dict, mi: np.ndarray, position_to_row: dict[int, int], row_to_position: np.ndarray,
                 n_sectors: int, threshold: float, long_sep: int, n_random: int,
                 rng: np.random.RandomState) -> dict[str, Any]:
    pmap = position_map(bundle)
    z_all, z_long, mi_long, sizes = [], [], [], []
    for sector in bundle_sectors(bundle, n_sectors, threshold):
        rows = np.array([position_to_row[int(pmap[m])] for m in sector
                         if 0 <= int(m) < len(pmap) and int(pmap[m]) in position_to_row], dtype=np.int64)
        if len(rows) < 2:
            continue
        r = _sector_z(mi, rows, row_to_position[rows], row_to_position, long_sep, n_random, rng)
        sizes.append(r["sector_size"])
        if "coev_z_all" in r:
            z_all.append(r["coev_z_all"])
        if "coev_z_long" in r:
            z_long.append(r["coev_z_long"])
        if r.get("mean_mi_long") is not None:
            mi_long.append(r["mean_mi_long"])

    def mean(xs):
        return float(np.mean(xs)) if xs else None
    return {"n_sectors_scored": len(sizes), "n_sectors_long": len(z_long), "mean_sector_size": mean(sizes),
            "coev_z_all": mean(z_all), "coev_z_long": mean(z_long), "mean_mi_long": mean(mi_long)}


def run(results_root: Path, quality_manifest: Path, metasheet: Path, output_root: Path, methods: list[str],
        *, extra_methods: list[str] = (), n_sectors: int = 5, threshold: float = 1.5,
        long_sep: int = LONG_SEPARATION, n_random: int = N_RANDOM, seed: int = SEED,
        max_length: int = MAX_LENGTH, stop_on_error: bool = False) -> int:
    """Score ``methods`` (+ ``extra_methods`` where present) on every protein with complete bundles.

    Proteins are selected on ``methods`` plus ``sca`` (which carries the alignment);
    ``extra_methods`` are scored where available without restricting the selection.
    """
    output_root = Path(output_root)
    gate = sorted(set(methods) | {"sca"})
    scored = list(methods) + [m for m in extra_methods if m not in methods]
    record = RunRecord(output_root, "evaluate coevolution", dict(
        results_root=results_root, methods=scored, selection_methods=gate, n_sectors=n_sectors,
        threshold=threshold, long_sep=long_sep, n_random=n_random, seed=seed, max_length=max_length))
    rows = load_selection(quality_manifest, metasheet, gate, set(), require_structure=False)
    out, failures = [], []
    for row in rows:
        slug = row["slug"]
        try:
            sca = load_bundle(results_root, slug, "sca")
            msa, weights = np.asarray(sca["msa_matrix"]), np.asarray(sca["weights"], dtype=np.float64)
            sca_map = position_map(sca)
            length = msa.shape[1]
            if length != len(sca_map):
                raise ValueError(f"alignment length {length} != SCA position map {len(sca_map)}")
            if length > max_length:
                failures.append({"slug": slug, "error": f"too_long_{length}"})
                continue
            mi = mutual_information_apc(msa, weights)
            row_to_position = sca_map.astype(np.int64)
            position_to_row = {int(sca_map[r]): r for r in range(length)}
            for method in scored:
                try:
                    result = score_method(load_bundle(results_root, slug, method), mi, position_to_row,
                                          row_to_position, n_sectors, threshold, long_sep, n_random,
                                          rng_for(seed, slug, method))
                except Exception as exc:  # noqa: BLE001 - missing optional method
                    result = {"error": str(exc)}
                out.append({"slug": slug, "dataset_id": row.get("dataset_id", ""),
                            "sample_class": row.get("sample_class") or "unclassified", "method": method,
                            "msa_neff": float(weights.sum()), "length": int(length), **result})
            record.log(slug=slug, split="coevolution", status="ok")
        except Exception as exc:  # noqa: BLE001
            failures.append({"slug": slug, "error": str(exc), "traceback": traceback.format_exc()})
            if stop_on_error:
                record.finish("failed", stop_reason=str(exc))
                raise
    write_csv(output_root / "sector_coevolution_summary.csv", out)
    write_csv(output_root / "sector_coevolution_by_method.csv", group_summary(out, ("method",)))
    (output_root / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    record.finish("complete", n_proteins=len(rows), n_failures=len(failures),
                  failed=[f["slug"] for f in failures])
    return 1 if failures and len(failures) == len(rows) else 0

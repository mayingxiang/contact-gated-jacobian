"""DMS function axis: enrichment of sector residues among mutation-sensitive positions.

Per-position sensitivity is computed from single substitutions (default: mean
absolute DMS score). Positions whose sensitivity exceeds the assay mean by more
than one SD are "sensitive". For each sector with at least two residues in the
assay, a 2 x 2 table (sector / not sector x sensitive / not sensitive, over
assayed positions) is formed. The reported score is the mean over scorable
sectors of the odds ratio with 0.5 added to every cell
(``mean_odds_ratio_haldane05``); the uncorrected mean odds ratio is also written.

Sector loadings are thresholded in their stored dtype (float32 for the
matched read-out).
"""

from __future__ import annotations

import csv
import json
import traceback
from pathlib import Path

import numpy as np

from ..core.bundle import load_bundle, read_csv, write_csv
from ..core.records import RunRecord
from .common import bundle_sectors, class_counts

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
SENSITIVITY_METHODS = ("mean_abs_effect", "neg_mean_effect", "neg_median_effect", "frac_lowest_quartile")


def parse_mutant(mutant: str) -> list[tuple[str, int, str]]:
    out = []
    for part in mutant.split(":"):
        part = part.strip()
        if len(part) < 3 or not part[1:-1].isdigit():
            continue
        out.append((part[0], int(part[1:-1]), part[-1]))
    return out


def load_singles(csv_path: Path, mutant_col: str = "mutant", score_col: str = "DMS_score") -> dict:
    """Single substitutions with finite scores from a ProteinGym CSV."""
    mutations, scores = [], []
    with open(csv_path, newline="") as handle:
        reader = csv.DictReader(handle)
        for column in (mutant_col, score_col):
            if column not in reader.fieldnames:
                raise ValueError(f"Column '{column}' not found in {csv_path}")
        for row in reader:
            mutant, value = row[mutant_col], row[score_col]
            if not mutant or not value or ":" in mutant:
                continue
            try:
                score = float(value)
            except (ValueError, TypeError):
                continue
            if not np.isfinite(score):
                continue
            parsed = parse_mutant(mutant)
            if len(parsed) != 1:
                continue
            mutations.append(parsed[0])
            scores.append(score)
    return {"mutations": mutations, "scores": np.array(scores, dtype=np.float64),
            "n_mutations": len(mutations), "filepath": str(csv_path)}


def score_matrix(dms: dict) -> tuple[np.ndarray, np.ndarray]:
    """(positions[1-based], scores[positions, 20]) with NaN for unmeasured substitutions."""
    wild_type: dict[int, str] = {}
    for wt, pos, _ in dms["mutations"]:
        wild_type.setdefault(pos, wt)
    positions = np.array(sorted(wild_type), dtype=int)
    matrix = np.full((len(positions), 20), np.nan, dtype=np.float64)
    row = {p: i for i, p in enumerate(positions)}
    column = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    for (_wt, pos, mut), score in zip(dms["mutations"], dms["scores"]):
        if mut in column and pos in row:
            matrix[row[pos], column[mut]] = float(score)
    return positions, matrix


def positional_sensitivity(dms: dict, method: str = "mean_abs_effect") -> tuple[np.ndarray, np.ndarray]:
    """Per-position sensitivity.

    ``mean_abs_effect`` (reported) is the mean absolute score over measured substitutions.
    The three alternatives, which assume higher scores are fitter, are minus the mean
    score, minus the median score, and the fraction of substitutions in the lowest
    quartile of all single-mutant scores of the assay.
    """
    positions, m = score_matrix(dms)
    if method == "mean_abs_effect":
        values = np.nanmean(np.abs(m), axis=-1)
    elif method == "neg_mean_effect":
        values = -np.nanmean(m, axis=1)
    elif method == "neg_median_effect":
        values = -np.nanmedian(m, axis=1)
    elif method == "frac_lowest_quartile":
        observed = ~np.isnan(m)
        cutoff = np.nanpercentile(m[observed], 25)
        values = np.where(observed, m <= cutoff, False).sum(axis=1) / observed.sum(axis=1)
    else:
        raise ValueError(f"Unknown sensitivity method: {method}")
    return positions, values


def contingency(positions: np.ndarray, sensitivity: np.ndarray, sector_positions: np.ndarray,
                sensitive_sd: float = 1.0) -> dict:
    cutoff = np.mean(sensitivity) + sensitive_sd * np.std(sensitivity)
    sensitive = set(positions[sensitivity > cutoff])
    sector, assayed = set(sector_positions), set(positions)
    a = len(sector & sensitive)
    b = len(sector & assayed) - a
    c = len(sensitive) - a
    d = len(assayed) - a - b - c
    raw = (float("inf") if a * d > 0 else 0.0) if b * c == 0 else (a * d) / (b * c)
    return {"a": a, "b": b, "c": c, "d": d, "odds_ratio": float(raw),
            "odds_ratio_haldane05": ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))}


def score_method(bundle: dict, positions: np.ndarray, sensitivity: np.ndarray, n_sectors: int = 5,
                 threshold: float = 1.5, sensitive_sd: float = 1.0) -> dict:
    """Per-sector tables and the per-protein means for one method."""
    vectors = np.asarray(bundle["eigenvectors"])
    length = vectors.shape[0]
    raw_map = bundle.get("position_map")
    pmap = (np.arange(length, dtype=np.int64) if raw_map is None
            else np.array([raw_map.get(str(i), raw_map.get(i, i)) for i in range(length)], dtype=np.int64)
            if isinstance(raw_map, dict) else np.asarray(raw_map, dtype=np.int64))
    assayed = np.array(positions, dtype=int)
    sectors_out, odds, haldane = [], [], []
    for k, sector in enumerate(bundle_sectors(bundle, n_sectors, threshold, dtype=None)):
        sector = np.asarray(sector, dtype=int)
        if len(sector) == 0:
            sectors_out.append({"sector_id": k, "sector_size": 0, "status": "empty"})
            continue
        residues = np.array(pmap[sector] + 1, dtype=int)
        overlap = np.intersect1d(residues, assayed)
        if len(overlap) < 2:
            sectors_out.append({"sector_id": k, "sector_size": len(sector), "overlap_with_dms": len(overlap),
                                "status": "insufficient_dms_overlap"})
            continue
        table = contingency(positions, sensitivity, residues, sensitive_sd)
        odds.append(table["odds_ratio"])
        haldane.append(table["odds_ratio_haldane05"])
        sectors_out.append({"sector_id": k, "sector_size": len(sector), "overlap_with_dms": len(overlap),
                            "status": "ok", **table})
    return {"sectors": sectors_out, "n_valid_sectors": len(haldane),
            "mean_odds_ratio": float(np.mean(odds)) if odds else None,
            "mean_odds_ratio_haldane05": float(np.mean(haldane)) if haldane else None}


def select_from_metasheet(metasheet: Path, methods: list[str]) -> list[dict[str, str]]:
    rows = [r for r in read_csv(metasheet)
            if r.get("manifest_status") == "ready"
            and all(r.get(f"{m}_status") == "complete" for m in methods)]
    rows.sort(key=lambda r: (r.get("sample_class") or "unclassified", r.get("dataset_id") or r.get("slug") or ""))
    return rows


def run(results_root: Path, metasheet: Path, output_root: Path, methods: list[str], *, n_sectors: int = 5,
        threshold: float = 1.5, sensitive_sd: float = 1.0, sensitivity_method: str = "mean_abs_effect",
        stop_on_error: bool = False) -> int:
    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate dms", dict(
        results_root=results_root, metasheet=metasheet, methods=methods, n_sectors=n_sectors,
        threshold=threshold, sensitive_sd=sensitive_sd, sensitivity_method=sensitivity_method))
    rows = select_from_metasheet(metasheet, methods)
    out, sector_rows, failures = [], [], []
    for row in rows:
        slug = row["slug"]
        try:
            dms = load_singles(Path(row["dms_csv"]))
            positions, sensitivity = positional_sensitivity(dms, sensitivity_method)
            for method in methods:
                result = score_method(load_bundle(results_root, slug, method), positions, sensitivity,
                                      n_sectors, threshold, sensitive_sd)
                out.append({"slug": slug, "dataset_id": row.get("dataset_id", ""),
                            "sample_class": row.get("sample_class") or "unclassified", "method": method,
                            "dms_n_mutations": dms["n_mutations"], "dms_n_positions": len(positions),
                            "n_valid_sectors": result["n_valid_sectors"],
                            "mean_odds_ratio": result["mean_odds_ratio"],
                            "mean_odds_ratio_haldane05": result["mean_odds_ratio_haldane05"]})
                sector_rows.extend({"slug": slug, "method": method, **s} for s in result["sectors"])
            record.log(slug=slug, split="dms", status="ok")
        except Exception as exc:  # noqa: BLE001
            failures.append({"slug": slug, "error": str(exc), "traceback": traceback.format_exc()})
            if stop_on_error:
                record.finish("failed", stop_reason=str(exc))
                raise
    write_csv(output_root / "dms_per_sample.csv", out)
    write_csv(output_root / "dms_sectors.csv", sector_rows)
    (output_root / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    record.finish("complete", n_proteins=len(rows), class_counts=class_counts(rows), n_failures=len(failures))
    return 1 if failures else 0

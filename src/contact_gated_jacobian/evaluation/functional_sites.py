"""Curated functional-site enrichment axis (and its category, interface and phosphosite breakouts).

For each protein the union of its sectors (in canonical positions, restricted to
positions the method covers) is compared with annotated sites. The overlap is
z-scored against ``n_random`` random residue sets of the same size drawn from the
covered positions, with ``rng_for(seed, slug, method, "union")``.

Annotation file format: ``{"annotations": {accession: {"sequence": str, "sites":
[{"type": str, "start": int, "end": int}, ...]}}}`` with 1-based UniProt positions.
Sites are placed on the canonical sequence when the two sequences are identical
or one contains the other.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..core.bundle import load_bundle, position_map
from ..core.records import RunRecord
from ..core.seeds import rng_for
from .common import bundle_sectors

N_RANDOM = 2000


def sequence_offset(canonical: str, uniprot: str) -> int | None:
    """``o`` such that canonical[i] corresponds to uniprot[o + i]; None if neither contains the other."""
    if not canonical or not uniprot:
        return None
    if canonical == uniprot:
        return 0
    j = uniprot.find(canonical)
    if j >= 0:
        return j
    j = canonical.find(uniprot)
    return -j if j >= 0 else None


def site_positions(sites: list[dict], offset: int, length: int) -> set[int]:
    out: set[int] = set()
    for site in sites:
        for u in range(int(site["start"]), int(site["end"]) + 1):
            c = (u - 1) - offset
            if 0 <= c < length:
                out.add(c)
    return out


def slug_accessions(metadata_csv: Path) -> dict[str, str]:
    """slug -> UniProt accession (``uniprot_accession`` or the prefix of ``uniprot_query_id``)."""
    out: dict[str, str] = {}
    with Path(metadata_csv).open() as handle:
        for row in csv.DictReader(handle):
            accession = (row.get("uniprot_accession") or "").strip()
            if not accession:
                query = (row.get("uniprot_query_id") or "").strip()
                accession = query.split("_")[0] if query else ""
            if accession:
                out[row["slug"]] = accession
    return out


def enrichment_z(functional: np.ndarray, universe: int, n: int, k: int,
                 rng: np.random.RandomState, n_random: int) -> tuple[float, float]:
    """z of an overlap ``k`` for an ``n``-residue set against random same-size sets; returns (z, mean)."""
    if n == 0:
        return 0.0, 0.0
    draws = np.empty(n_random)
    for t in range(n_random):
        draws[t] = functional[rng.choice(universe, size=n, replace=False)].sum()
    mu, sd = draws.mean(), draws.std()
    return float((k - mu) / sd if sd > 0 else 0.0), float(mu)


def score(results_root: Path, annotations: dict, accessions: dict[str, str], methods: list[str], *,
          n_sectors: int = 5, threshold: float = 1.5, n_random: int = N_RANDOM, seed: int = 0,
          site_type: str | None = None, bundle_methods: dict[str, str] | None = None,
          methods_by_slug: dict[str, list[str]] | None = None) -> tuple[list[dict], list[dict]]:
    """Per-protein and per-method rows, with optional alternate bundle names for the same methods."""
    site_type = site_type.strip().lower() if site_type else None
    bundle_methods = bundle_methods or {}
    per_protein: list[dict] = []
    totals = {m: {"k": 0, "n": 0, "K": 0, "U": 0, "z": []} for m in methods}
    slugs = methods_by_slug if methods_by_slug is not None else (
        d.name for d in Path(results_root).iterdir() if d.is_dir())
    for slug in sorted(slugs):
        accession = accessions.get(slug)
        if not accession or accession not in annotations:
            continue
        entry = annotations[accession]
        sites = entry.get("sites") or []
        if site_type is not None:
            sites = [s for s in sites if str(s.get("type", "")).strip().lower() == site_type]
        if not sites:
            continue
        for method in (methods_by_slug[slug] if methods_by_slug is not None else methods):
            try:
                bundle = load_bundle(results_root, slug, bundle_methods.get(method, method))
            except Exception:  # noqa: BLE001 - method absent for this protein
                continue
            canonical = bundle.get("canonical_sequence") or bundle.get("sequence")
            if not canonical:
                continue
            offset = sequence_offset(canonical, entry.get("sequence", ""))
            if offset is None:
                continue
            functional_positions = site_positions(sites, offset, len(canonical))
            if not functional_positions:
                continue
            pmap = position_map(bundle)
            universe = {int(pmap[m]) for m in range(len(pmap)) if 0 <= int(pmap[m]) < len(canonical)}
            functional = functional_positions & universe
            if not functional:
                continue
            ordered = np.array(sorted(universe))
            mask = np.array([u in functional for u in ordered])
            sector_sets = []
            for sector in bundle_sectors(bundle, n_sectors, threshold):
                positions = {int(pmap[int(m)]) for m in sector if 0 <= int(m) < len(pmap)} & universe
                if positions:
                    sector_sets.append(positions)
            if not sector_sets:
                continue
            union = set().union(*sector_sets)
            n, k = len(union), len(union & functional)
            z, mu = enrichment_z(mask, len(universe), n, k, rng_for(seed, slug, method, "union"), n_random)
            per_protein.append({"slug": slug, "accession": accession, "method": method,
                                "universe": len(universe), "n_func": len(functional), "n_sector": n,
                                "overlap": k, "n_sectors_scored": len(sector_sets),
                                "expected": round(float(mu), 3),
                                "enrich_z": round(float(z), 3)})
            t = totals[method]
            t["k"] += k
            t["n"] += n
            t["K"] += len(functional)
            t["U"] += len(universe)
            t["z"].append(z)
    summary = []
    for method in methods:
        t = totals[method]
        if not t["z"]:
            continue
        a, b, c = t["k"], t["n"] - t["k"], t["K"] - t["k"]
        d = t["U"] - t["n"] - t["K"] + t["k"]
        odds = (a * d) / (b * c) if b > 0 and c > 0 and d > 0 else float("nan")
        base = t["K"] / t["U"] if t["U"] else 0.0
        rate = t["k"] / t["n"] if t["n"] else 0.0
        summary.append({"method": method, "n_proteins": len(t["z"]), "pooled_overlap": t["k"],
                        "pooled_sector_res": t["n"], "pooled_func_res": t["K"], "pooled_universe": t["U"],
                        "sector_funcsite_rate": round(rate, 4), "background_funcsite_rate": round(base, 4),
                        "enrichment_ratio": round(rate / base, 3) if base else float("nan"),
                        "pooled_odds_ratio": round(odds, 3),
                        "mean_enrich_z": round(float(np.mean(t["z"])), 3),
                        "median_enrich_z": round(float(np.median(t["z"])), 3)})
    return per_protein, summary


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def run(results_root: Path, annotations_path: Path, metadata_csv: Path, output_root: Path, methods: list[str],
        **options) -> int:
    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate functional-sites", dict(
        results_root=results_root, annotations=annotations_path, metadata_csv=metadata_csv,
        methods=methods, **options))
    payload = json.loads(Path(annotations_path).read_text())
    per_protein, summary = score(results_root, payload["annotations"], slug_accessions(metadata_csv),
                                 methods, **options)
    _write(output_root / "functional_site_per_sample.csv", per_protein)
    _write(output_root / "functional_site_by_method.csv", summary)
    for row in summary:
        record.log(split="functional_sites", **row)
    record.finish("complete" if summary else "empty", n_proteins=len({r["slug"] for r in per_protein}),
                  per_protein_rows=len(per_protein), annotation_meta=payload.get("_meta", {}))
    return 0 if summary else 1

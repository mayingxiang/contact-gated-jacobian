"""Structural continuity axis (density_z) on experimentally determined structures.

Each sector is mapped to the deposited chain (method row -> sample position by the
bundle's position map, sample -> structure by global alignment). Its Cα contact
density (8 Å, |i - j| > 3) is z-scored against 1,000 random residue sets of the
same size, seeded ``42 + sector index``; density_z is the mean over sectors with at
least two mapped residues.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from ..core.bundle import as_float, json_default, load_bundle, position_map, write_csv
from ..core.graph import clustering_coefficient, connected_components, contact_density, \
    largest_connected_component_size
from ..core.records import RunRecord
from ..core.structure import contact_map, global_alignment, load_chain, map_sequence_to_structure, \
    read_sequence_file
from .common import bundle_sectors, class_counts, group_summary, load_selection

N_RANDOM = 1000
SEED_OFFSET = 42


def random_baseline(contacts: np.ndarray, size: int, n_random: int = N_RANDOM, seed: int = 42) -> dict:
    rng = np.random.RandomState(seed)
    n = len(contacts)
    out = {k: np.zeros(n_random) for k in ("lcc_sizes", "lcc_fractions", "clustering_coeffs", "contact_densities")}
    for t in range(n_random):
        positions = rng.choice(n, size=size, replace=False)
        sub = contacts[np.ix_(positions, positions)]
        lcc = largest_connected_component_size(sub)
        out["lcc_sizes"][t] = lcc
        out["lcc_fractions"][t] = lcc / size
        out["clustering_coeffs"][t] = clustering_coefficient(sub)
        out["contact_densities"][t] = contact_density(sub)
    return out


def _z_and_p(observed: float, null: np.ndarray) -> tuple[float, float, float, float]:
    """z against the null (0 when the null has no spread) and one-sided empirical P."""
    mu, sigma = np.mean(null), np.std(null)
    z = (observed - mu) / sigma if sigma > 0 else 0.0
    return float(z), float(np.mean(null >= observed)), float(mu), float(sigma)


def sector_metrics(contacts: np.ndarray, positions: np.ndarray, n_random: int = N_RANDOM, seed: int = 42) -> dict:
    size = len(positions)
    if size < 2:
        return {"sector_size": size, "error": "Sector too small (< 2 residues) for graph analysis"}
    sub = contacts[np.ix_(positions, positions)]
    lcc = largest_connected_component_size(sub)
    components = connected_components(sub)
    observed = {"lcc": lcc / size, "cc": clustering_coefficient(sub), "density": contact_density(sub)}
    null = random_baseline(contacts, size, n_random=n_random, seed=seed)
    lz, lp, lmu, lsd = _z_and_p(observed["lcc"], null["lcc_fractions"])
    cz, cp, cmu, csd = _z_and_p(observed["cc"], null["clustering_coeffs"])
    dz, dp, dmu, dsd = _z_and_p(observed["density"], null["contact_densities"])
    return {
        "sector_size": size, "sector_positions": positions.tolist(), "n_components": len(components),
        "component_sizes": sorted([len(c) for c in components], reverse=True),
        "lcc_size": lcc, "lcc_fraction": float(observed["lcc"]), "lcc_null_mean": lmu, "lcc_null_std": lsd,
        "lcc_zscore": lz, "lcc_pvalue": lp,
        "clustering_coefficient": float(observed["cc"]), "cc_null_mean": cmu, "cc_null_std": csd,
        "cc_zscore": cz, "cc_pvalue": cp,
        "contact_density": float(observed["density"]), "density_null_mean": dmu, "density_null_std": dsd,
        "density_zscore": dz, "density_pvalue": dp,
    }


def summarize(valid: list[dict]) -> dict:
    if not valid:
        return {"error": "No valid sectors to summarise"}
    n = len(valid)
    sig = {k: sum(1 for s in valid if s[f"{k}_pvalue"] < 0.05) for k in ("lcc", "cc", "density")}
    fraction = max(sig.values()) / n
    return {
        "n_valid_sectors": n,
        "mean_lcc_fraction": float(np.mean([s["lcc_fraction"] for s in valid])),
        "mean_lcc_zscore": float(np.mean([s["lcc_zscore"] for s in valid])),
        "mean_clustering_coefficient": float(np.mean([s["clustering_coefficient"] for s in valid])),
        "mean_cc_zscore": float(np.mean([s["cc_zscore"] for s in valid])),
        "mean_contact_density": float(np.mean([s["contact_density"] for s in valid])),
        "mean_density_zscore": float(np.mean([s["density_zscore"] for s in valid])),
        "n_significant_lcc_p05": sig["lcc"], "n_significant_cc_p05": sig["cc"],
        "n_significant_density_p05": sig["density"],
        "interpretation": ("STRONG" if fraction >= 0.8 else "MODERATE" if fraction >= 0.5 else "WEAK")
                          + " structural continuity",
    }


def _method_to_structure(bundle: dict, pmap: np.ndarray, sample_to_structure: dict[int, int],
                         structure_sequence: str) -> tuple[dict[int, int], str]:
    mapping = {m: sample_to_structure[int(s)] for m, s in enumerate(pmap) if int(s) in sample_to_structure}
    if mapping:
        return mapping, "position_map_to_sample_sequence_alignment"
    sequence = bundle.get("sequence")
    if isinstance(sequence, str) and len(sequence) == np.asarray(bundle["eigenvectors"]).shape[0]:
        return global_alignment(sequence, structure_sequence), "method_sequence_alignment"
    return {}, "unmapped"


def score_method(bundle: dict, sample_to_structure: dict[int, int], structure_sequence: str,
                 contacts: np.ndarray, residue_ids: list[str], n_sectors: int = 5,
                 threshold: float = 1.5, n_random: int = N_RANDOM) -> dict[str, Any]:
    vectors = np.asarray(bundle["eigenvectors"], dtype=np.float64)
    to_structure, how = _method_to_structure(bundle, position_map(bundle), sample_to_structure, structure_sequence)
    sectors = bundle_sectors(bundle, n_sectors, threshold)
    results = []
    for k, sector in enumerate(sectors):
        idx = np.array([to_structure[int(p)] for p in sector if int(p) in to_structure], dtype=np.int64)
        if len(idx) < 2:
            results.append({"sector_id": k + 1, "sector_size_analysis": int(len(sector)),
                            "sector_size_structure": int(len(idx)), "error": "Too few positions mapped to structure"})
            continue
        metrics = sector_metrics(contacts, idx, n_random=n_random, seed=SEED_OFFSET + k)
        metrics.update(sector_id=k + 1, sector_positions_analysis=sector.tolist(),
                       sector_positions_structure=idx.tolist(),
                       structure_residue_ids=[residue_ids[i] for i in idx])
        results.append(metrics)
    summary = summarize([s for s in results if "error" not in s])
    scores = [as_float(summary.get(k)) for k in ("mean_lcc_zscore", "mean_cc_zscore", "mean_density_zscore")]
    scores = [v for v in scores if v is not None]
    summary["structural_continuity_z_mean"] = float(np.mean(scores)) if scores else ""
    return {"status": "ok" if "error" not in summary else "skipped", "mapping_method": how,
            "n_positions_mapped": len(to_structure), "method_length": int(vectors.shape[0]),
            "mapping_coverage": float(len(to_structure) / max(vectors.shape[0], 1)),
            "n_sectors_evaluated": len(sectors), "sectors": results, "summary": summary}


def run(results_root: Path, quality_manifest: Path, metasheet: Path, output_root: Path, methods: list[str],
        *, source_filter=("pdb_from_dataset_id", "uniprot_pdb"), n_sectors: int = 5, threshold: float = 1.5,
        contact_threshold: float = 8.0, n_random: int = N_RANDOM,
        stop_on_error: bool = False) -> int:
    """Score ``methods`` on every selected protein; writes per-protein and per-method tables."""
    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate structure", dict(
        results_root=results_root, quality_manifest=quality_manifest, metasheet=metasheet, methods=methods,
        source_filter=sorted(source_filter), n_sectors=n_sectors, threshold=threshold,
        contact_threshold=contact_threshold, n_random=n_random))
    rows = load_selection(quality_manifest, metasheet, methods, set(source_filter))
    summary_rows, sector_rows, failures = [], [], []
    for row in rows:
        slug = row["slug"]
        try:
            sample_sequence = read_sequence_file(Path(row["sequence_path"]))
            chain = row.get("best_chain") or "A"
            coords, residue_ids, structure_sequence = load_chain(Path(row["structure_path"]), chain)
            contacts = contact_map(coords, threshold=contact_threshold)
            n_contacts = int(np.sum(contacts) / 2)
            sample_to_structure, mapping = map_sequence_to_structure(sample_sequence, structure_sequence)
            detail = {"slug": slug, "dataset_id": row.get("dataset_id", ""), "structure_id": row.get("structure_id", ""),
                      "best_chain": chain, "structure_length": len(coords), "structure_contacts": n_contacts,
                      "sample_structure_mapping": mapping, "methods": {}}
            for method in methods:
                result = score_method(load_bundle(results_root, slug, method), sample_to_structure,
                                      structure_sequence, contacts, residue_ids, n_sectors, threshold, n_random)
                detail["methods"][method] = result
                base = {"slug": slug, "dataset_id": row.get("dataset_id", ""),
                        "sample_class": row.get("sample_class") or "unclassified",
                        "biological_class": row.get("biological_class", ""), "method": method}
                summary_rows.append({**base, "status": result["status"],
                                     "structure_source": row.get("structure_source", ""),
                                     "structure_id": row.get("structure_id", ""), "best_chain": chain,
                                     "structure_length": len(coords), "structure_contacts": n_contacts,
                                     "quality_structure_coverage": row.get("structure_coverage", ""),
                                     "mapping_method": result["mapping_method"],
                                     "sample_structure_mapping": mapping,
                                     "method_length": result["method_length"],
                                     "n_positions_mapped": result["n_positions_mapped"],
                                     "mapping_coverage": result["mapping_coverage"],
                                     "n_sectors_evaluated": result["n_sectors_evaluated"],
                                     **{k: v for k, v in result["summary"].items() if not isinstance(v, (dict, list))}})
                for sector in result["sectors"]:
                    sector_rows.append({**base, "sector_id": sector.get("sector_id", ""),
                                        "status": "skipped" if "error" in sector else "ok",
                                        "error": sector.get("error", ""),
                                        **{k: v for k, v in sector.items() if not isinstance(v, (dict, list))}})
            directory = output_root / "per_sample" / slug
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "structural_continuity_results.json").write_text(
                json.dumps(detail, indent=2, default=json_default) + "\n")
            record.log(slug=slug, split="structure", n_methods=len(methods), status="ok")
        except Exception as exc:  # noqa: BLE001 - recorded per protein
            failures.append({"slug": slug, "error": str(exc), "traceback": traceback.format_exc()})
            record.log(slug=slug, split="structure", status="failed", error=str(exc))
            if stop_on_error:
                record.finish("failed", stop_reason=str(exc))
                raise
    write_csv(output_root / "structural_continuity_summary.csv", summary_rows)
    write_csv(output_root / "structural_continuity_sectors.csv", sector_rows)
    write_csv(output_root / "structural_continuity_by_class.csv", group_summary(summary_rows, ("sample_class", "method")))
    write_csv(output_root / "structural_continuity_by_method.csv", group_summary(summary_rows, ("method",)))
    (output_root / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    record.finish("complete" if not failures else "complete_with_failures", n_proteins=len(rows),
                  class_counts=class_counts(rows), n_failures=len(failures),
                  failed=[f["slug"] for f in failures])
    return 1 if failures else 0

"""Burial of annotated allosteric residues relative to active-site residues (Table S2).

Burial is a residue's degree in the Cα contact graph, z-scored within the
protein. The primary test permutes allosteric / active-site labels within each
protein (20,000 permutations, ``RandomState(seed)``) and compares the mean over
proteins of (mean allosteric z - mean active-site z) in absolute value; P is
``(hits + 1) / (n + 1)``. A Wilcoxon test over per-protein median differences is
reported as a cross-check when at least six proteins are scored.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..core.bundle import position_map
from ..core.records import RunRecord
from .conduit import typed_rows
from .contiguity import GRAPHS, contacts_in_method_space
from .functional_sites import slug_accessions

MIN_GRAPH_COVERAGE = 0.99
N_PERMUTATIONS = 20000


def burial_z(contacts: np.ndarray) -> np.ndarray:
    degree = np.asarray(contacts > 0, dtype=np.float64).sum(axis=1)
    sd = degree.std()
    return np.zeros_like(degree) if sd <= 0 else (degree - degree.mean()) / sd


def permutation_test(groups: list[tuple[np.ndarray, np.ndarray]], n_perm: int, seed: int) -> dict:
    def delta(gs):
        return float(np.mean([a.mean() - b.mean() for a, b in gs]))

    observed = delta(groups)
    rng = np.random.RandomState(seed)
    hits = 0
    for _ in range(n_perm):
        shuffled = []
        for a, b in groups:
            pool = np.concatenate([a, b])
            rng.shuffle(pool)
            shuffled.append((pool[:a.size], pool[a.size:]))
        if abs(delta(shuffled)) >= abs(observed):
            hits += 1
    return {"test": "within_protein_label_permutation", "n_proteins": len(groups),
            "n_residues": int(sum(a.size + b.size for a, b in groups)), "n_permutations": n_perm,
            "mean_delta": round(observed, 4), "permutation_p": float((hits + 1) / (n_perm + 1))}


def run(results_root: Path, annotations_path: Path, metadata_csv: Path, output_root: Path, graph: str = "of3",
        *, allosteric_type: str = "Allosteric", reference_type: str = "Active site",
        n_perm: int = N_PERMUTATIONS, seed: int = 0) -> int:
    from scipy.stats import wilcoxon

    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate burial", dict(results_root=results_root, graph=graph,
                                                          n_perm=n_perm, seed=seed))
    payload = json.loads(Path(annotations_path).read_text())
    annotations = payload.get("annotations", payload)
    accessions = slug_accessions(metadata_csv)
    graph_method = GRAPHS[graph]
    per_protein, groups, skipped, pooled_a, pooled_b = [], [], [], [], []
    for slug in sorted(d.name for d in Path(results_root).iterdir() if d.is_dir()):
        entry = annotations.get(accessions.get(slug)) if accessions.get(slug) else None
        if not entry or not entry.get("sites"):
            continue
        graph_path = Path(results_root) / slug / graph_method / f"{graph_method}_data.npy"
        esmc_path = Path(results_root) / slug / "esmc" / "esmc_data.npy"
        if not graph_path.exists() or not esmc_path.exists():
            skipped.append({"slug": slug, "reason": "missing bundle"})
            continue
        esmc = np.load(esmc_path, allow_pickle=True).item()
        contacts, coverage = contacts_in_method_space(esmc, np.load(graph_path, allow_pickle=True).item())
        if coverage < MIN_GRAPH_COVERAGE:
            skipped.append({"slug": slug, "reason": f"graph coverage {coverage:.3f}"})
            continue
        contacts = (np.asarray(contacts) > 0).astype(np.int8)
        np.fill_diagonal(contacts, 0)
        pmap = position_map(esmc)
        z = burial_z(contacts)
        allosteric = sorted(typed_rows(entry, esmc, pmap, allosteric_type))
        reference = sorted(typed_rows(entry, esmc, pmap, reference_type))
        if not allosteric or not reference:
            skipped.append({"slug": slug, "reason": f"n_allosteric={len(allosteric)} n_reference={len(reference)}"})
            continue
        za, zb = z[allosteric], z[reference]
        pooled_a.extend(float(v) for v in za)
        pooled_b.extend(float(v) for v in zb)
        groups.append((za, zb))
        per_protein.append({"slug": slug, "accession": accessions.get(slug), "n_residues": int(z.size),
                            "n_allosteric": len(allosteric), "n_reference": len(reference),
                            "median_allosteric_burial_z": round(float(np.median(za)), 4),
                            "median_reference_burial_z": round(float(np.median(zb)), 4),
                            "delta_allo_minus_ref": round(float(np.median(za) - np.median(zb)), 4),
                            "frac_allosteric_below_average": round(float(np.mean(za < 0)), 4),
                            "frac_reference_below_average": round(float(np.mean(zb < 0)), 4)})
    if len(per_protein) < 3:
        record.finish("failed", stop_reason=f"only {len(per_protein)} proteins scorable", skipped=skipped)
        raise SystemExit(f"only {len(per_protein)} proteins carry both annotation types with a usable graph")
    d = np.array([p["delta_allo_minus_ref"] for p in per_protein], dtype=float)
    cross_check = {"test": "wilcoxon_paired_by_protein", "n_proteins": int(d.size),
                   "median_delta": round(float(np.median(d)), 4), "mean_delta": round(float(d.mean()), 4),
                   "frac_proteins_allosteric_less_buried": round(float(np.mean(d < 0)), 4),
                   "wilcoxon_p": None}
    if d.size >= 6:
        try:
            cross_check["wilcoxon_p"] = float(wilcoxon(d).pvalue)
        except ValueError:
            pass
    a, b = np.array(pooled_a), np.array(pooled_b)
    summary = {"graph_source": graph, "burial_measure": "ca_8A_contact_degree_z_within_protein",
               "n_proteins_scored": int(d.size), "primary": permutation_test(groups, n_perm, seed),
               "cross_check_paired_by_protein": cross_check,
               "pooled_descriptive": {"n_allosteric_residues": int(a.size), "n_reference_residues": int(b.size),
                                      "median_allosteric_burial_z": round(float(np.median(a)), 4),
                                      "median_reference_burial_z": round(float(np.median(b)), 4)},
               "skipped": skipped}
    with (output_root / "allosteric_burial_per_protein.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_protein[0].keys()))
        writer.writeheader()
        writer.writerows(per_protein)
    (output_root / "allosteric_burial_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    record.finish("complete", **summary["primary"])
    return 0

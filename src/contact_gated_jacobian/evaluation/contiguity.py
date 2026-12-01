"""Sector contiguity on a contact graph the gate did not use.

For each sector the fraction of its residues in the largest connected component
of the contact subgraph is computed and averaged over sectors. The average is
z-scored against 500 null realizations, each drawing random residue sets matched
to the observed sector sizes (``rng_for(seed, slug, method)``). Functional
residues inside sectors that lie in the sector's largest component are pooled
over sectors and proteins (``func_in_lcc_frac``).

Graph sources: ``esmfold2`` (ESMFold2 contacts), ``experimental`` (deposited
structure; at least 30 % of a method's rows must map) and ``of3``.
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
from .functional_sites import sequence_offset, site_positions, slug_accessions

GRAPHS = {"of3": "oracle_of3pred_adj", "esmfold2": "esmfold2", "esmfold2_minsep1": "esmfold2_minsep1",
          "experimental": "experimental_adj"}
MIN_COVERAGE = 0.3
N_RANDOM = 500
LONG_SEPARATION = 12


def graph_position_map(graph: dict) -> np.ndarray:
    n = int(np.asarray(graph["matrix"]).shape[0])
    raw = graph.get("position_map")
    if raw is None:
        raise ValueError("graph bundle has no position_map")
    if isinstance(raw, dict):
        return np.array([raw.get(str(i), raw.get(i, -1)) for i in range(n)], dtype=np.int64)
    return np.asarray(raw, dtype=np.int64)


def contacts_in_method_space(bundle: dict, graph: dict) -> tuple[np.ndarray, float]:
    """Graph contacts re-indexed onto the method's rows via canonical positions; returns (C, coverage)."""
    method_map, graph_map = position_map(bundle), graph_position_map(graph)
    contacts = np.asarray(graph["matrix"], dtype=np.float64)
    length = len(method_map)
    canonical_to_graph = {int(graph_map[g]): g for g in range(len(graph_map))}
    index = np.array([canonical_to_graph.get(int(method_map[i]), -1) for i in range(length)], dtype=np.int64)
    valid = np.where(index >= 0)[0]
    out = np.zeros((length, length), dtype=np.float64)
    if valid.size:
        out[np.ix_(valid, valid)] = contacts[np.ix_(index[valid], index[valid])]
    return out, float(valid.size / max(length, 1))


def components(sub: np.ndarray) -> tuple[int, np.ndarray]:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    return connected_components(csr_matrix(sub.astype(bool)), directed=False)


def lcc_fraction(sub: np.ndarray) -> float:
    k = sub.shape[0]
    if k <= 1:
        return 1.0
    n, labels = components(sub)
    return 1.0 if n <= 1 else float(np.bincount(labels).max()) / k


def functional_rows(entry: dict, bundle: dict, pmap: np.ndarray) -> set[int]:
    canonical = bundle.get("canonical_sequence") or bundle.get("sequence")
    uniprot = entry.get("sequence", "")
    if not canonical or not uniprot:
        return set()
    offset = sequence_offset(canonical, uniprot)
    if offset is None:
        return set()
    canonical_to_row = {int(pmap[m]): m for m in range(len(pmap))}
    return {canonical_to_row[c] for c in site_positions(entry["sites"], offset, len(canonical))
            if c in canonical_to_row}


def score(results_root: Path, annotations: dict, accessions: dict[str, str], methods: list[str], graph: str, *,
          n_sectors: int = 5, threshold: float = 1.5, n_random: int = N_RANDOM,
          long_sep: int = LONG_SEPARATION, seed: int = 0, min_coverage: float = MIN_COVERAGE):
    graph_method = GRAPHS[graph]
    per_protein = []
    totals = {m: {"lcc": [], "z": [], "long": [], "fs": 0, "fl": 0} for m in methods}
    for slug in sorted(d.name for d in Path(results_root).iterdir() if d.is_dir()):
        path = Path(results_root) / slug / graph_method / f"{graph_method}_data.npy"
        if not path.exists():
            continue
        graph_bundle = np.load(path, allow_pickle=True).item()
        entry = annotations.get(accessions.get(slug)) if accessions.get(slug) else None
        has_sites = bool(entry and entry.get("sites"))
        for method in methods:
            try:
                bundle = load_bundle(results_root, slug, method)
                contacts, coverage = contacts_in_method_space(bundle, graph_bundle)
            except Exception:  # noqa: BLE001 - method or mapping unavailable
                continue
            length = contacts.shape[0]
            if length < 4 or coverage < min_coverage:
                continue
            contacts = (np.asarray(contacts) > 0).astype(np.int8)
            np.fill_diagonal(contacts, 0)
            pmap = position_map(bundle)
            sectors = [s[(s >= 0) & (s < length)] for s in bundle_sectors(bundle, n_sectors, threshold)]
            sectors = [np.unique(s) for s in sectors if len(np.unique(s)) >= 2]
            if not sectors:
                continue
            functional = functional_rows(entry, bundle, pmap) if has_sites else set()
            fractions, long_edges, n_func, n_func_lcc = [], 0, 0, 0
            for sector in sectors:
                sub = contacts[np.ix_(sector, sector)]
                fractions.append(lcc_fraction(sub))
                iu = np.triu_indices(len(sector), k=1)
                long_edges += int(((sub[iu] > 0) & (np.abs(sector[iu[0]] - sector[iu[1]]) > long_sep)).sum())
                hits = functional & {int(x) for x in sector}
                if hits:
                    n_func += len(hits)
                    n, labels = components(sub)
                    if n <= 1:
                        n_func_lcc += len(hits)
                    else:
                        big = np.bincount(labels).argmax()
                        where = {int(sector[i]): i for i in range(len(sector))}
                        n_func_lcc += sum(1 for f in hits if labels[where[f]] == big)
            observed = float(np.mean(fractions))
            sizes = [len(s) for s in sectors]
            rng = rng_for(seed, slug, method)
            null = np.empty(n_random)
            universe = np.arange(length)
            for t in range(n_random):
                null[t] = np.mean([lcc_fraction(contacts[np.ix_(idx, idx)])
                                   for idx in (rng.choice(universe, size=min(k, length), replace=False)
                                               for k in sizes)])
            z = float((observed - null.mean()) / null.std()) if null.std() > 0 else 0.0
            per_protein.append({"slug": slug, "method": method, "L": length, "n_sectors": len(sectors),
                                "lcc_frac": round(observed, 4), "lcc_frac_z": round(z, 3),
                                "long_edges": long_edges, "n_func_in_sector": n_func, "n_func_in_lcc": n_func_lcc})
            t = totals[method]
            t["lcc"].append(observed)
            t["z"].append(z)
            t["long"].append(long_edges)
            t["fs"] += n_func
            t["fl"] += n_func_lcc
    summary = [{"method": m, "n_proteins": len(t["z"]), "mean_lcc_frac": round(float(np.mean(t["lcc"])), 4),
                "mean_lcc_frac_z": round(float(np.mean(t["z"])), 3),
                "median_lcc_frac_z": round(float(np.median(t["z"])), 3),
                "mean_long_edges": round(float(np.mean(t["long"])), 2),
                "func_in_sector": t["fs"], "func_in_lcc": t["fl"],
                "func_in_lcc_frac": round(t["fl"] / t["fs"], 3) if t["fs"] else None, "graph_source": graph}
               for m, t in totals.items() if t["z"]]
    return per_protein, summary


def common_cohort_summary(per_protein: list[dict], methods: list[str]) -> list[dict]:
    """Per-method means and pooled functional-residue fractions on the proteins scored for every method."""
    scored = {m: {r["slug"] for r in per_protein if r["method"] == m} for m in methods}
    common = set.intersection(*scored.values()) if scored else set()
    out = []
    for m in methods:
        rows = [r for r in per_protein if r["method"] == m and r["slug"] in common]
        if not rows:
            continue
        in_sector, in_lcc = sum(r["n_func_in_sector"] for r in rows), sum(r["n_func_in_lcc"] for r in rows)
        out.append({"method": m, "n_proteins": len(rows),
                    "mean_lcc_frac": round(float(np.mean([r["lcc_frac"] for r in rows])), 4),
                    "mean_lcc_frac_z": round(float(np.mean([r["lcc_frac_z"] for r in rows])), 3),
                    "func_in_sector": in_sector, "func_in_lcc": in_lcc,
                    "func_in_lcc_frac": round(in_lcc / in_sector, 3) if in_sector else None})
    return out


def run(results_root: Path, annotations_path: Path, metadata_csv: Path, output_root: Path, methods: list[str],
        graph: str, **options) -> int:
    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate contiguity", dict(results_root=results_root, graph=graph,
                                                              methods=methods, **options))
    payload = json.loads(Path(annotations_path).read_text())
    per_protein, summary = score(results_root, payload.get("annotations", {}), slug_accessions(metadata_csv),
                                 methods, graph, **options)
    common = common_cohort_summary(per_protein, methods)
    for name, rows in (("sector_connectivity_per_sample.csv", per_protein),
                       ("sector_connectivity_by_method.csv", summary),
                       ("sector_connectivity_by_method_common.csv", common)):
        with (output_root / name).open("w", newline="") as handle:
            if rows:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    record.finish("complete" if summary else "empty", n_proteins=len({r["slug"] for r in per_protein}))
    return 0 if summary else 1

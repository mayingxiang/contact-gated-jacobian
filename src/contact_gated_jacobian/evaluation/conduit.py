"""Allosteric conduit test on the allostery panel.

A chain is bridged when one sector's contact subgraph has a connected component
containing an allosteric residue and a distinct active-site residue. Each
(chain, method) bridging probability under the null is estimated from 2,000
realizations of random residue sets matched to the sector sizes (a realization
counts as bridged at its first bridging set; ``rng_for(seed, slug, method)``).
The observed number of bridged chains is tested with a one-sided
Poisson-binomial tail over those probabilities.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from ..core.bundle import load_bundle, position_map
from ..core.records import RunRecord
from ..core.seeds import rng_for
from .common import bundle_sectors
from .contiguity import GRAPHS, contacts_in_method_space
from .functional_sites import sequence_offset, site_positions, slug_accessions

N_RANDOM = 2000


def poisson_binomial_sf(rates: list[float], k: int) -> float:
    """P(X >= k) for a sum of independent Bernoulli(rates)."""
    if k <= 0:
        return 1.0
    probs = [1.0]
    for p in rates:
        nxt = [0.0] * (len(probs) + 1)
        for j, pr in enumerate(probs):
            nxt[j] += pr * (1.0 - p)
            nxt[j + 1] += pr * p
        probs = nxt
    return float(sum(probs[k:])) if k < len(probs) else 0.0


def typed_rows(entry: dict, bundle: dict, pmap: np.ndarray, site_type: str) -> set[int]:
    canonical = bundle.get("canonical_sequence") or bundle.get("sequence")
    uniprot = entry.get("sequence", "")
    if not canonical or not uniprot:
        return set()
    offset = sequence_offset(canonical, uniprot)
    if offset is None:
        return set()
    sites = [s for s in entry.get("sites", []) if str(s.get("type", "")).strip().lower() == site_type.lower()]
    if not sites:
        return set()
    canonical_to_row = {int(pmap[m]): m for m in range(len(pmap))}
    return {canonical_to_row[c] for c in site_positions(sites, offset, len(canonical)) if c in canonical_to_row}


def bridges(contacts: np.ndarray, residues, pole_a: set[int], pole_b: set[int]) -> tuple[bool, float | None]:
    """Whether a component of the residues' subgraph links distinct residues of the two poles, and the shortest path."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, shortest_path

    residues = np.asarray(sorted({int(x) for x in residues}), dtype=np.int64)
    if residues.size < 2:
        return False, None
    sub = (contacts[np.ix_(residues, residues)] > 0).astype(np.int8)
    n, labels = connected_components(csr_matrix(sub.astype(bool)), directed=False)
    where = {int(residues[i]): i for i in range(residues.size)}
    a_local = [where[a] for a in pole_a if a in where]
    b_local = [where[b] for b in pole_b if b in where]
    if not a_local or not b_local:
        return False, None
    distances, best = None, None
    for component in range(n):
        nodes = set(np.where(labels == component)[0].tolist())
        pairs = [(a, b) for a in a_local if a in nodes for b in b_local if b in nodes
                 if residues[a] != residues[b]]
        if not pairs:
            continue
        if distances is None:
            distances = shortest_path(csr_matrix(sub.astype(int)), method="D", directed=False, unweighted=True)
        for a, b in pairs:
            d = distances[a, b]
            if np.isfinite(d) and (best is None or d < best):
                best = float(d)
    return (True, best) if best is not None else (False, None)


def score(results_root: Path, annotations: dict, accessions: dict[str, str], methods: list[str], graph: str, *,
          n_sectors: int = 5, threshold: float = 1.5, n_random: int = N_RANDOM, seed: int = 0,
          type_a: str = "Allosteric", type_b: str = "Active site"):
    graph_method = GRAPHS[graph]
    ta, tb = type_a.strip().lower(), type_b.strip().lower()
    per_chain = []
    totals = {m: {"n": 0, "bridged": 0, "expected": 0.0, "rates": [], "lengths": []} for m in methods}
    for slug in sorted(d.name for d in Path(results_root).iterdir() if d.is_dir()):
        path = Path(results_root) / slug / graph_method / f"{graph_method}_data.npy"
        if not path.exists():
            continue
        graph_bundle = np.load(path, allow_pickle=True).item()
        accession = accessions.get(slug)
        entry = annotations.get(accession) if accession else None
        if not entry:
            continue
        types = {str(s.get("type", "")).strip().lower() for s in entry.get("sites", [])}
        if ta not in types or tb not in types:
            continue
        for method in methods:
            try:
                bundle = load_bundle(results_root, slug, method)
                contacts, coverage = contacts_in_method_space(bundle, graph_bundle)
            except Exception:  # noqa: BLE001
                continue
            length = contacts.shape[0]
            if length < 4 or coverage < 0.3:
                continue
            contacts = (np.asarray(contacts) > 0).astype(np.int8)
            np.fill_diagonal(contacts, 0)
            pmap = position_map(bundle)
            pole_a = {a for a in typed_rows(entry, bundle, pmap, type_a) if 0 <= a < length}
            pole_b = {b for b in typed_rows(entry, bundle, pmap, type_b) if 0 <= b < length}
            if not pole_a or not pole_b:
                continue
            sectors = [np.unique(s[(s >= 0) & (s < length)]) for s in bundle_sectors(bundle, n_sectors, threshold)]
            sectors = [s for s in sectors if s.size >= 2]
            if not sectors:
                continue
            observed, n_bridging, conduit = 0, 0, None
            for sector in sectors:
                hit, path_length = bridges(contacts, sector, pole_a, pole_b)
                if hit:
                    observed, n_bridging = 1, n_bridging + 1
                    if path_length is not None:
                        conduit = path_length if conduit is None else min(conduit, path_length)
            sizes = [int(s.size) for s in sectors]
            rng = rng_for(seed, slug, method)
            hits = 0
            for _ in range(n_random):
                for k in sizes:
                    if bridges(contacts, rng.choice(length, size=min(k, length), replace=False), pole_a, pole_b)[0]:
                        hits += 1
                        break
            rate = hits / n_random
            se = math.sqrt(rate * (1 - rate) / n_random) if 0 < rate < 1 else 0.0
            z = (observed - rate) / se if se > 0 else (float("inf") if observed > rate else 0.0)
            per_chain.append({"slug": slug, "accession": accession, "method": method, "L": length,
                              "n_allo": len(pole_a), "n_act": len(pole_b), "n_sectors": len(sectors),
                              "bridged": observed, "n_bridging_sectors": n_bridging,
                              "conduit_len": round(conduit, 2) if conduit is not None else "",
                              "null_bridge_rate": round(rate, 4),
                              "bridge_z": round(z, 3) if math.isfinite(z) else "inf"})
            t = totals[method]
            t["n"] += 1
            t["bridged"] += observed
            t["expected"] += rate
            t["rates"].append(rate)
            if conduit is not None:
                t["lengths"].append(conduit)
    summary = [{"method": m, "graph_source": graph, "n_proteins": t["n"], "n_bridged": t["bridged"],
                "bridged_frac": round(t["bridged"] / t["n"], 3), "expected_bridged_count": round(t["expected"], 3),
                "expected_bridged_frac": round(t["expected"] / t["n"], 3),
                "enrich_p": round(poisson_binomial_sf(t["rates"], t["bridged"]), 4),
                "mean_conduit_len": round(float(np.mean(t["lengths"])), 2) if t["lengths"] else ""}
               for m, t in totals.items() if t["n"]]
    return per_chain, summary


def run(results_root: Path, annotations_path: Path, metadata_csv: Path, output_root: Path, methods: list[str],
        graph: str, **options) -> int:
    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate conduit", dict(results_root=results_root, graph=graph,
                                                           methods=methods, **options))
    annotations = json.loads(Path(annotations_path).read_text()).get("annotations", {})
    per_chain, summary = score(results_root, annotations, slug_accessions(metadata_csv), methods, graph, **options)
    for name, rows in (("conduit_per_sample.csv", per_chain), ("conduit_by_method.csv", summary)):
        with (output_root / name).open("w", newline="") as handle:
            if rows:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    record.finish("complete" if summary else "empty", n_chains=len({r["slug"] for r in per_chain}))
    return 0 if summary else 1

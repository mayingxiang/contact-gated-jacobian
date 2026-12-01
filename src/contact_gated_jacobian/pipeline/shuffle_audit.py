"""Shuffled-contact sensitivity analysis with 100 independent seeds per assay (Methods 4.6).

For each assay and replicate ``r`` a contact map with the same number of
contacts is drawn with ``numpy.random.default_rng(seed)``, where ``seed`` is the
first four bytes (little-endian) of SHA-256 of ``"independent-shuffle-v1\\0<slug>\\0<r>"``.
The ESM-C coupling is gated with it (α = 5), APC-corrected and read out (five
leading eigenvectors, 1.5 SD).

Scores use closed-form nulls so that 100 replicates stay tractable:

* curated sites: hypergeometric z of the sector-union overlap;
* DMS: mean over sectors of the 0.5-corrected odds ratio (the reported estimator);
* structure: exact z of the number of contacts induced by each sector's residues
  in the experimental structure, averaged over sectors.

The real gate (matched read-out) and the ungated Jacobian are scored the same
way. An assay is kept on an axis when every arm, including the original
ungated read-out, the stored single shuffle and all replicates, has a score. The
one-sided empirical P is ``(1 + k) / (1 + n_replicates)``, with ``k`` the number of
replicates whose mean paired gain is at least the real gain.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..core.bundle import load_bundle, read_csv, write_csv
from ..core.records import RunRecord

ALPHA, N_MODES, THRESHOLD = 5.0, 5, 1.5
AXES = ("curated", "dms", "structure")
SITE_TYPES = {"active site", "binding site", "calcium binding", "dna binding", "metal binding", "site"}


def replicate_seed(slug: str, replicate: int) -> int:
    digest = hashlib.sha256(f"independent-shuffle-v1\0{slug}\0{replicate}".encode()).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _square(matrix) -> np.ndarray:
    out = np.asarray(matrix, dtype=np.float64)
    if out.ndim != 2 or out.shape[0] != out.shape[1] or not np.all(np.isfinite(out)):
        raise ValueError("expected a finite square matrix")
    return out


def _apc(matrix: np.ndarray, zero_input_diagonal: bool = True) -> np.ndarray:
    x = _square(matrix).copy()
    if zero_input_diagonal:
        np.fill_diagonal(x, 0.0)
    grand = float(x.mean())
    if not np.isfinite(grand) or abs(grand) < np.finfo(np.float64).tiny:
        raise ValueError("APC global mean is zero or non-finite")
    out = x - (x.mean(axis=1, keepdims=True) @ x.mean(axis=0, keepdims=True)) / grand
    np.fill_diagonal(out, 0.0)
    return out


def _sectors(matrix: np.ndarray) -> tuple[np.ndarray, ...]:
    values, vectors = np.linalg.eigh(_square(matrix))
    vectors = vectors[:, np.argsort(values)[::-1]][:, :N_MODES]
    out = []
    for k in range(vectors.shape[1]):
        w = np.abs(vectors[:, k])
        out.append(np.flatnonzero(w > float(w.mean() + THRESHOLD * w.std())).astype(np.int64))
    return tuple(out)


def stored_sectors(bundle: dict) -> tuple[np.ndarray, ...]:
    vectors = np.asarray(bundle["eigenvectors"], dtype=np.float64)
    out = []
    for k in range(min(N_MODES, vectors.shape[1])):
        w = np.abs(vectors[:, k])
        out.append(np.flatnonzero(w > w.mean() + THRESHOLD * w.std()))
    return tuple(out)


def _position_map(bundle: dict, length: int) -> np.ndarray:
    raw = bundle["position_map"]
    pmap = (np.array([raw.get(str(i), raw.get(i, -1)) for i in range(length)], dtype=np.int64)
            if isinstance(raw, dict) else np.asarray(raw, dtype=np.int64))
    if pmap.shape != (length,) or len(set(pmap.tolist())) != length:
        raise ValueError("position map must be one-to-one with one entry per row")
    return pmap


def mapped_contacts(base: dict, contacts: dict) -> tuple[np.ndarray, float]:
    raw = _square(base["coupling"])
    base_map = _position_map(base, raw.shape[0])
    graph = _square(contacts["matrix"])
    lookup = {int(c): i for i, c in enumerate(_position_map(contacts, graph.shape[0]))}
    index = np.array([lookup.get(int(c), -1) for c in base_map])
    valid = np.flatnonzero(index >= 0)
    out = np.zeros((len(base_map), len(base_map)))
    if valid.size:
        out[np.ix_(valid, valid)] = graph[np.ix_(index[valid], index[valid])]
    np.fill_diagonal(out, 0.0)
    return out, float(valid.size / max(len(base_map), 1))


def gated_sectors(base: dict, contacts: np.ndarray) -> tuple[np.ndarray, ...]:
    source = _square(base["coupling"]).copy()
    np.fill_diagonal(source, 0.0)
    gate = _square(contacts).copy()
    np.fill_diagonal(gate, 0.0)
    return _sectors(_apc(source * (1.0 + ALPHA * gate)))


def shuffled_map(contacts: np.ndarray, seed: int) -> np.ndarray:
    upper_contacts = np.triu((contacts > 0).astype(np.int8), 1)
    n = contacts.shape[0]
    upper = np.triu_indices(n, k=1)
    chosen = np.random.default_rng(seed).choice(len(upper[0]), size=int(upper_contacts.sum()), replace=False)
    out = np.zeros((n, n))
    out[upper[0][chosen], upper[1][chosen]] = 1.0
    return out + out.T


# --------------------------------------------------------------------------- closed-form scores

def hypergeometric_z(universe: int, functional: int, selected: int, overlap: int) -> float:
    if selected == 0 or universe <= 1:
        return 0.0
    mean = selected * functional / universe
    variance = (selected * (functional / universe) * (1 - functional / universe)
                * ((universe - selected) / (universe - 1)))
    return float((overlap - mean) / math.sqrt(variance)) if variance > 0 else 0.0


def _falling(sample: int, population: int, order: int) -> float:
    if sample < order or population < order:
        return 0.0
    out = 1.0
    for k in range(order):
        out *= (sample - k) / (population - k)
    return out


def induced_edge_z(adjacency: np.ndarray, selected: np.ndarray) -> float:
    """Exact z of the number of contacts among ``selected`` versus a uniform subset of the same size."""
    graph = np.triu((_square(adjacency) > 0).astype(np.int8), 1)
    graph = graph + graph.T
    n, chosen = graph.shape[0], np.unique(np.asarray(selected, dtype=np.int64))
    k = len(chosen)
    if k < 2 or n < 2:
        return 0.0
    observed = float(graph[np.ix_(chosen, chosen)].sum() / 2)
    edges = float(graph.sum() / 2)
    degree = graph.sum(axis=1).astype(np.float64)
    shared = float(np.sum(degree * (degree - 1) / 2))
    disjoint = edges * (edges - 1) / 2 - shared
    p2, p3, p4 = _falling(k, n, 2), _falling(k, n, 3), _falling(k, n, 4)
    variance = edges * (p2 - p2 * p2) + 2 * shared * (p3 - p2 * p2) + 2 * disjoint * (p4 - p2 * p2)
    if -1e-10 < variance < 0:
        variance = 0.0
    if variance < 0:
        raise ValueError(f"negative variance {variance}")
    return float((observed - edges * p2) / math.sqrt(variance)) if variance > 0 else 0.0


def dms_sensitivity(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Mean |score| per position over single substitutions (last row wins for a repeated substitution)."""
    substitutions = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            mutant = (row.get("mutant") or "").strip()
            if not mutant or ":" in mutant or len(mutant) < 3 or not mutant[1:-1].isdigit() \
                    or mutant[-1] not in "ACDEFGHIKLMNPQRSTVWY":
                continue
            try:
                score = float(row.get("DMS_score"))
            except (TypeError, ValueError):
                continue
            if np.isfinite(score):
                substitutions[(int(mutant[1:-1]), mutant[-1])] = abs(score)
    by_position = defaultdict(list)
    for (position, _), value in substitutions.items():
        by_position[position].append(value)
    positions = np.array(sorted(by_position), dtype=np.int64)
    return positions, np.array([np.mean(by_position[int(p)]) for p in positions], dtype=np.float64)


def dms_score(sectors, pmap, positions, sensitivity) -> float | None:
    cutoff = float(sensitivity.mean() + sensitivity.std())
    sensitive, universe = set(map(int, positions[sensitivity > cutoff])), set(map(int, positions))
    values = []
    for sector in sectors:
        inside = {int(pmap[int(i)]) + 1 for i in sector if 0 <= int(i) < len(pmap)} & universe
        if len(inside) < 2:
            continue
        a = len(inside & sensitive)
        b, c = len(inside) - a, len(sensitive) - a
        d = len(universe) - a - b - c
        values.append(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5)))
    return float(np.mean(values)) if values else None


def structure_chain(path: Path, chain_id: str) -> tuple[np.ndarray, str]:
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.SeqUtils import seq1

    parser = MMCIFParser(QUIET=True) if Path(path).suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    model = next(parser.get_structure("s", str(path)).get_models())
    coords, letters, seen = [], [], set()
    for residue in model[chain_id]:
        if "CA" not in residue or tuple(residue.id) in seen:
            continue
        seen.add(tuple(residue.id))
        aa = seq1(residue.resname, custom_map={"MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y"})
        letters.append(aa if len(aa) == 1 else "X")
        coords.append(np.asarray(residue["CA"].coord, dtype=np.float64))
    return np.vstack(coords), "".join(letters)


def structure_score(sectors, pmap, sample_to_structure: dict[int, int], contacts: np.ndarray) -> float | None:
    values = []
    for sector in sectors:
        mapped = np.array(sorted({sample_to_structure[int(pmap[int(i)])] for i in sector
                                  if int(pmap[int(i)]) in sample_to_structure}), dtype=np.int64)
        if len(mapped) >= 2:
            values.append(induced_edge_z(contacts, mapped))
    return float(np.mean(values)) if values else None


def paired_stats(a: dict[str, float], b: dict[str, float]) -> dict:
    from scipy.stats import wilcoxon

    common = sorted(set(a) & set(b))
    if not common:
        return {"n": 0}
    av, bv = np.array([a[s] for s in common]), np.array([b[s] for s in common])
    delta = av - bv
    return {"n": len(common), "mean_a": float(av.mean()), "mean_b": float(bv.mean()),
            "mean_delta": float(delta.mean()), "median_delta": float(np.median(delta)),
            "fraction_a_gt_b": float(np.mean(av > bv)),
            "wilcoxon_p": 1.0 if np.allclose(delta, 0.0) else float(wilcoxon(av, bv).pvalue)}


# --------------------------------------------------------------------------- run

def run(results_root: Path, cohorts: dict[str, list[str]], manifest: Path, metadata_csv: Path, annotations: Path,
        quality_manifest: Path, output_root: Path, n_replicates: int = 100, min_coverage: float = 0.5) -> int:
    """``cohorts`` maps each axis to its assay list (the Figure 2 cohorts: 70, 152 and 128)."""
    from ..core.structure import global_alignment
    from ..evaluation.functional_sites import sequence_offset, slug_accessions

    output_root = Path(output_root)
    record = RunRecord(output_root, "analysis shuffle-audit", dict(results_root=results_root, n_replicates=n_replicates,
                                                                 cohort_sizes={k: len(v) for k, v in cohorts.items()}))
    sites = json.loads(Path(annotations).read_text())["annotations"]
    accessions = slug_accessions(metadata_csv)
    prepared = {r["slug"]: r for r in read_csv(manifest)}
    quality = {r["slug"]: r for r in read_csv(quality_manifest)}
    arms = ("original_base", "original_real", "stored_shuffle", "base", "real")
    scores = {axis: {**{arm: {} for arm in arms}, "shuffles": [dict() for _ in range(n_replicates)]} for axis in AXES}
    rows = []
    for slug in sorted(set().union(*map(set, cohorts.values()))):
        base = load_bundle(results_root, slug, "esmc")
        contacts, coverage = mapped_contacts(base, load_bundle(results_root, slug, "oracle_of3pred_adj"))
        if coverage < min_coverage:
            raise ValueError(f"{slug}: contact coverage {coverage:.3f} below {min_coverage}")
        pmap = _position_map(base, _square(base["coupling"]).shape[0])
        sector_sets = {
            "original_base": _sectors(_apc(base["coupling"], zero_input_diagonal=False)),
            "original_real": gated_sectors(base, contacts),
            "stored_shuffle": stored_sectors(load_bundle(results_root, slug, "esmc_of3gated_shuf_a5")),
            "base": stored_sectors(base),
            "real": stored_sectors(load_bundle(results_root, slug, "esmc_of3gated_a5")),
        }
        scorers = {}
        if slug in cohorts["curated"]:
            canonical = str(base.get("canonical_sequence") or base.get("sequence") or "")
            entry = sites[accessions[slug]]
            offset = sequence_offset(canonical, str(entry.get("sequence") or ""))
            universe = {int(p) for p in pmap if 0 <= int(p) < len(canonical)}
            functional = {(u - 1) - offset for s in entry.get("sites") or []
                          if str(s.get("type", "")).strip().lower() in SITE_TYPES
                          for u in range(int(s["start"]), int(s["end"]) + 1)
                          if 0 <= (u - 1) - offset < len(canonical)} & universe

            def curated(sectors, universe=universe, functional=functional):
                union = set().union(*(set(s.tolist()) for s in sectors))
                chosen = {int(pmap[int(i)]) for i in union if 0 <= int(i) < len(pmap)} & universe
                return hypergeometric_z(len(universe), len(functional), len(chosen), len(chosen & functional))
            scorers["curated"] = curated
        if slug in cohorts["dms"]:
            positions, sensitivity = dms_sensitivity(Path(prepared[slug]["dms_csv"]))
            scorers["dms"] = lambda sectors, p=positions, s=sensitivity: dms_score(sectors, pmap, p, s)
        if slug in cohorts["structure"]:
            row = quality[slug]
            sample = "".join(l.strip() for l in Path(row["sequence_path"]).read_text().splitlines() if not l.startswith(">"))
            coords, structure_sequence = structure_chain(Path(row["structure_path"]), row["best_chain"].strip())
            delta = coords[:, None, :] - coords[None, :, :]
            graph = (np.sqrt(np.sum(delta * delta, axis=2)) <= 8.0).astype(np.int8)
            for separation in range(4):
                i = np.arange(0, len(coords) - separation)
                graph[i, i + separation] = 0
                graph[i + separation, i] = 0
            mapping = global_alignment(sample, structure_sequence)
            scorers["structure"] = lambda sectors, m=mapping, g=graph: structure_score(sectors, pmap, m, g)
        replicate_sectors = [gated_sectors(base, shuffled_map(contacts, replicate_seed(slug, r)))
                             for r in range(n_replicates)]
        for axis, scorer in scorers.items():
            for arm, sectors in sector_sets.items():
                value = scorer(sectors)
                if value is not None and np.isfinite(value):
                    scores[axis][arm][slug] = value
            for r, sectors in enumerate(replicate_sectors):
                value = scorer(sectors)
                if value is not None and np.isfinite(value):
                    scores[axis]["shuffles"][r][slug] = value
        record.log(slug=slug, split="shuffle_audit", axes=sorted(scorers))
    summary = {}
    for axis in AXES:
        data = scores[axis]
        kept = sorted(s for s in cohorts[axis]
                      if all(s in data[arm] for arm in ("original_base", "original_real", "stored_shuffle"))
                      and all(s in replicate for replicate in data["shuffles"]) and s in data["base"] and s in data["real"])
        restrict = lambda values: {s: values[s] for s in kept}  # noqa: E731
        real = paired_stats(restrict(data["real"]), restrict(data["base"]))
        replicates = [paired_stats(restrict(v), restrict(data["base"])) for v in data["shuffles"]]
        deltas = np.array([r["mean_delta"] for r in replicates])
        k = int(np.sum(deltas >= real["mean_delta"]))
        rows.append({"axis": axis, "control": "real_gate", **real})
        rows.extend({"axis": axis, "control": "shuffle", "replicate": i, **r} for i, r in enumerate(replicates))
        summary[axis] = {"n": len(kept), "real_mean_delta": real["mean_delta"], "real_wilcoxon_p": real["wilcoxon_p"],
                         "shuffle_mean_delta_mean": float(deltas.mean()), "shuffle_mean_delta_max": float(deltas.max()),
                         "n_shuffles_at_least_real": k, "empirical_p": (1 + k) / (1 + len(deltas))}
    write_csv(output_root / "shuffle_audit_replicates.csv", rows)
    write_csv(output_root / "shuffle_audit_summary.csv", [{"axis": a, **s} for a, s in summary.items()])
    record.finish("complete", **{f"{a}_{k}": v for a, s in summary.items() for k, v in s.items()})
    return 0

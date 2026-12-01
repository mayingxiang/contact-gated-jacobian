"""Matched test of sector co-membership against pairwise DMS epistasis (Methods 4.9).

For each residue pair measured as double mutants whose single mutants are also
measured, epistasis is ``s_ij - (s_i + s_j)`` and the pair outcome ``Y`` is the
median absolute epistasis over its alleles. Pairs are testable when separated by
at least 6 positions and not in contact on the OF3 graph. Co-sector pairs
(cases) are compared with cross-sector pairs (controls) within strata of
(protein, sequence-separation bin, burial tertile, single-mutant-sensitivity
tertile); burial is the smaller Cα contact degree of the two residues.

Statistic: stratified Cliff's delta pooled over strata with at least one case
and one control. P: permutation of labels within strata. CI: bootstrap over
strata. Control: size-preserving random sector labels. The minimum detectable
delta at 80 % power is reported. All random draws come from one
``numpy.random.default_rng(seed)`` used in a fixed order (per protein and method:
permutation test, then bootstrap if the protein has enough cases; then per method
the pooled test, its bootstrap and a catalytic-class test whose result is not
reported; then the label shuffles).
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..core.bundle import load_bundle, position_map, read_csv, write_csv
from ..core.records import RunRecord
from .common import bundle_sectors
from .contiguity import GRAPHS, contacts_in_method_space
from .dms import parse_mutant

SEPARATION_EDGES = (6, 9, 13, 21, 41, 81)
CATALYTIC_CLASSES = {"enzyme", "kinase_signaling", "transcription_dna_binding", "transporter_channel"}


def pair_epistasis(dms_csv: Path) -> tuple[dict, dict]:
    """Per-pair epistasis summaries (1-based positions, a < b) and mean |single effect| per position."""
    singles: dict[tuple[int, str], float] = {}
    doubles = []
    with Path(dms_csv).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if "mutant" not in (reader.fieldnames or []) or "DMS_score" not in (reader.fieldnames or []):
            return {}, {}
        for row in reader:
            mutant, value = row.get("mutant", ""), row.get("DMS_score", "")
            if not mutant or value == "":
                continue
            try:
                score = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(score):
                continue
            parsed = parse_mutant(mutant)
            if len(parsed) == 1:
                singles[(parsed[0][1], parsed[0][2])] = score
            elif len(parsed) == 2:
                (_, p1, m1), (_, p2, m2) = parsed
                if p1 != p2:
                    doubles.append(((p1, m1), (p2, m2), score))
    signed: dict[tuple[int, int], list[float]] = defaultdict(list)
    single_values: dict[int, list[float]] = defaultdict(list)
    for (pos, _), s in singles.items():
        single_values[pos].append(abs(s))
    for (p1, m1), (p2, m2), s_ij in doubles:
        s_i, s_j = singles.get((p1, m1)), singles.get((p2, m2))
        if s_i is None or s_j is None:
            continue
        signed[(p1, p2) if p1 < p2 else (p2, p1)].append(s_ij - (s_i + s_j))
    pairs = {k: {"median": float(np.median(np.abs(v))), "mean": float(np.mean(np.abs(v))),
                 "signed_mean": float(np.mean(v)), "n_alleles": len(v)} for k, v in signed.items()}
    return pairs, {p: float(np.mean(v)) for p, v in single_values.items()}


def _protein_inputs(bundle: dict, graph: dict, n_sectors: int, threshold: float):
    pmap = position_map(bundle)
    length = int(len(pmap))
    canonical_to_row = {int(pmap[m]): m for m in range(length)}
    sectors = [np.unique(s[(s >= 0) & (s < length)]) for s in bundle_sectors(bundle, n_sectors, threshold)]
    sector_sets = [set(int(x) for x in s) for s in sectors if s.size >= 2]
    contacts, coverage = contacts_in_method_space(bundle, graph)
    contacts = (np.asarray(contacts) > 0).astype(np.int8)
    np.fill_diagonal(contacts, 0)
    coupling = None
    for key in ("coupling_apc", "coupling", "matrix"):
        if bundle.get(key) is not None:
            candidate = np.asarray(bundle[key], dtype=np.float64)
            if candidate.shape == (length, length):
                coupling = candidate
            break
    return sector_sets, contacts, contacts.sum(axis=1).astype(np.int64), coupling, canonical_to_row, length, float(coverage)


def testable_pairs(pairs, single_mag, sector_sets, contacts, degree, coupling, canonical_to_row, min_sep):
    records = []
    for (a, b), e in pairs.items():
        i, j = canonical_to_row.get(int(a) - 1), canonical_to_row.get(int(b) - 1)
        if i is None or j is None:
            continue
        separation = abs(int(a) - int(b))
        if separation < min_sep or contacts[i, j]:
            continue
        records.append({"a": int(a), "b": int(b), "i": i, "j": j, "sep": separation, "Y": e["median"],
                        "Y_mean": e["mean"], "signed": e["signed_mean"], "n_alleles": e["n_alleles"],
                        "case": int(any(i in s and j in s for s in sector_sets)),
                        "coord_min": int(min(degree[i], degree[j])),
                        "single_mag": 0.5 * (single_mag.get(int(a), 0.0) + single_mag.get(int(b), 0.0)),
                        "coupling": float(abs(coupling[i, j])) if coupling is not None else None})
    return records


def _tertiles(values) -> dict[int, int]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {}
    q1, q2 = np.quantile(arr, [1 / 3, 2 / 3])
    return {i: 0 if v <= q1 else (1 if v <= q2 else 2) for i, v in enumerate(arr)}


def assign_strata(records: list[dict], protein: str) -> None:
    burial = _tertiles([r["coord_min"] for r in records])
    single = _tertiles([r["single_mag"] for r in records])
    for i, r in enumerate(records):
        r["stratum"] = (protein, sum(1 for e in SEPARATION_EDGES if r["sep"] >= e), burial.get(i, 0), single.get(i, 0))


def _strata(records):
    groups = defaultdict(lambda: {"case": [], "ctrl": []})
    for r in records:
        groups[r["stratum"]]["case" if r["case"] else "ctrl"].append(r["Y"])
    strata, denominator = [], 0
    for g in groups.values():
        nc, nd = len(g["case"]), len(g["ctrl"])
        if nc and nd:
            strata.append((np.array(g["case"] + g["ctrl"], dtype=np.float64), nc))
            denominator += nc * nd
    return strata, denominator


def _dominance(case: np.ndarray, ctrl: np.ndarray) -> int:
    return int(np.sum(case[:, None] > ctrl[None, :]) - np.sum(case[:, None] < ctrl[None, :]))


def pooled_delta(strata, denominator) -> float:
    if denominator <= 0:
        return float("nan")
    return sum(_dominance(ys[:nc], ys[nc:]) for ys, nc in strata) / denominator


def matched_test(records, n_perm, rng) -> dict:
    strata, denominator = _strata(records)
    n_case = sum(nc for _, nc in strata)
    n_ctrl = sum(len(ys) - nc for ys, nc in strata)
    if denominator <= 0 or n_case < 1:
        return {"cliffs_delta": None, "perm_p": None, "n_case_matched": n_case, "n_ctrl_matched": n_ctrl,
                "n_strata_used": len(strata)}
    observed = pooled_delta(strata, denominator)
    at_least = 1
    for _ in range(n_perm):
        total = 0
        for ys, nc in strata:
            permuted = rng.permutation(ys)
            total += _dominance(permuted[:nc], permuted[nc:])
        if abs(total / denominator) >= abs(observed):
            at_least += 1
    se = np.sqrt((n_case + n_ctrl + 1) / (3.0 * n_case * n_ctrl))
    return {"cliffs_delta": round(float(observed), 4), "perm_p": round(at_least / (n_perm + 1), 4),
            "n_case_matched": n_case, "n_ctrl_matched": n_ctrl, "n_strata_used": len(strata),
            "mde_cliffs_delta": round(float((1.96 + 0.84) * se), 4)}


def stratum_bootstrap(records, n_boot, rng):
    groups = defaultdict(list)
    for r in records:
        groups[r["stratum"]].append(r)
    keys = [k for k, v in groups.items() if any(r["case"] for r in v) and any(not r["case"] for r in v)]
    if len(keys) < 2:
        return None, None
    deltas = []
    for _ in range(n_boot):
        sample = [r for k in (keys[i] for i in rng.integers(0, len(keys), len(keys))) for r in groups[k]]
        d = pooled_delta(*_strata(sample))
        if d == d:
            deltas.append(d)
    if not deltas:
        return None, None
    return round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)


def label_shuffle(records, meta, n_shuffle, rng):
    if not records:
        return None, None, None
    observed = pooled_delta(*_strata(records))
    by_slug = defaultdict(list)
    for r in records:
        by_slug[r["slug"]].append(r)
    deltas = []
    for _ in range(n_shuffle):
        relabeled = []
        for slug, rs in by_slug.items():
            length = meta[slug]["L"]
            fake = [set(rng.choice(length, size=min(k, length), replace=False).tolist()) for k in meta[slug]["sizes"]]
            relabeled.extend({**r, "case": int(any(r["i"] in s and r["j"] in s for s in fake))} for r in rs)
        d = pooled_delta(*_strata(relabeled))
        if d == d:
            deltas.append(d)
    if not deltas:
        return round(float(observed), 4), None, None
    deltas = np.array(deltas)
    return (round(float(observed), 4), round(float(np.mean(deltas)), 4),
            round(float((np.sum(np.abs(deltas) >= abs(observed)) + 1) / (len(deltas) + 1)), 4))


def run(results_root: Path, manifest: Path, output_root: Path, methods: list[str], *, metadata_csv: Path | None = None,
        graph: str = "of3", n_sectors: int = 5, threshold: float = 1.5, min_sep: int = 6, min_doubles: int = 20,
        min_cases_protein: int = 15, n_perm: int = 2000, n_boot: int = 1000, n_shuffle: int = 300,
        seed: int = 0) -> int:
    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate epistasis", dict(
        results_root=results_root, manifest=manifest, methods=methods, graph=graph, n_sectors=n_sectors,
        threshold=threshold, min_sep=min_sep, min_doubles=min_doubles, min_cases_protein=min_cases_protein,
        n_perm=n_perm, n_boot=n_boot, n_shuffle=n_shuffle, seed=seed))
    graph_method = GRAPHS[graph]
    dms_by_slug = {r.get("slug", ""): r.get("dms_csv", "") for r in read_csv(manifest)}
    classes = ({r.get("slug", ""): (r.get("sample_class") or r.get("biological_class") or "").strip()
                for r in read_csv(metadata_csv) if r.get("slug")} if metadata_csv and Path(metadata_csv).exists() else {})
    rng = np.random.default_rng(seed)
    per_protein, pooled_records = [], {m: [] for m in methods}
    pooled_meta = {m: {} for m in methods}
    for slug in sorted(dms_by_slug):
        dms_csv = dms_by_slug.get(slug, "")
        if not dms_csv or not Path(dms_csv).exists():
            continue
        try:
            pairs, single_mag = pair_epistasis(Path(dms_csv))
        except Exception:  # noqa: BLE001 - unreadable assay
            continue
        if not pairs or sum(p["n_alleles"] for p in pairs.values()) < min_doubles:
            continue
        graph_path = Path(results_root) / slug / graph_method / f"{graph_method}_data.npy"
        if not graph_path.exists():
            continue
        graph_bundle = np.load(graph_path, allow_pickle=True).item()
        for method in methods:
            try:
                sets, contacts, degree, coupling, c2r, length, coverage = _protein_inputs(
                    load_bundle(results_root, slug, method), graph_bundle, n_sectors, threshold)
            except Exception:  # noqa: BLE001
                continue
            if coverage < 0.3 or not sets:
                continue
            records = testable_pairs(pairs, single_mag, sets, contacts, degree, coupling, c2r, min_sep)
            n_case = sum(r["case"] for r in records)
            if n_case < 1:
                continue
            assign_strata(records, slug)
            pooled_records[method].extend({**r, "slug": slug} for r in records)
            pooled_meta[method][slug] = {"L": length, "sizes": [len(s) for s in sets]}
            result = matched_test(records, n_perm, rng)
            if result["n_case_matched"] >= min_cases_protein:
                lo, hi = stratum_bootstrap(records, n_boot, rng)
                per_protein.append({"slug": slug, "method": method, "biological_class": classes.get(slug, ""),
                                    "n_testable": len(records), "n_case": n_case, "n_control": len(records) - n_case,
                                    "median_Y_case": round(float(np.median([r["Y"] for r in records if r["case"]])), 4),
                                    "median_Y_control": round(float(np.median([r["Y"] for r in records if not r["case"]])), 4),
                                    "ci_lo": lo, "ci_hi": hi, **result})
    catalytic = {s for s, c in classes.items() if c in CATALYTIC_CLASSES}

    def medians(rs):
        cases, controls = [r["Y"] for r in rs if r["case"]], [r["Y"] for r in rs if not r["case"]]
        return (round(float(np.median(cases)), 4) if cases else "", round(float(np.median(controls)), 4) if controls else "")

    pooled = []
    for method in methods:
        records = pooled_records[method]
        if not records:
            continue
        result = matched_test(records, n_perm, rng)
        lo, hi = stratum_bootstrap(records, n_boot, rng)
        # Drawn but not reported: removing this test would change the random draws of the label shuffle below.
        subset = [r for r in records if r["slug"] in catalytic]
        if sum(r["case"] for r in subset) >= 1:
            matched_test(subset, n_perm, rng)
        mc, mk = medians(records)
        pooled.append({"method": method, "scope": "pooled_all", "n_proteins": len({r["slug"] for r in records}),
                       "n_testable": len(records), "n_case": sum(r["case"] for r in records),
                       "median_Y_case": mc, "median_Y_control": mk, "ci_lo": lo, "ci_hi": hi, **result})
    shuffles = []
    for method in methods:
        if not pooled_records[method]:
            continue
        observed, mean_shuffled, p = label_shuffle(pooled_records[method], pooled_meta[method], n_shuffle, rng)
        shuffles.append({"method": method, "obs_delta": observed, "shuffle_mean_delta": mean_shuffled,
                         "shuffle_p": p, "n_shuffle": n_shuffle})
    write_csv(output_root / "epistasis_by_protein.csv", per_protein)
    write_csv(output_root / "epistasis_pooled.csv", pooled)
    write_csv(output_root / "epistasis_label_shuffle.csv", shuffles)
    record.finish("complete" if pooled else "empty", pooled=pooled, label_shuffle=shuffles)
    return 0 if pooled else 1

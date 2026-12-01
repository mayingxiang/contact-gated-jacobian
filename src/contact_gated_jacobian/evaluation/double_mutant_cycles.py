"""Double-mutant-cycle tests: SKEMPI interaction energies and the Tsuboyama pair census.

SKEMPI: for each same-chain cycle (rows ``i``, ``j`` of the method bundle and
``abs_ddgint``), the method's ``|coupling_apc[i, j]|`` is compared with
``|ΔΔG_int|`` by Spearman correlation (label-permutation P, 5,000 permutations,
``rng_for(seed, method)``) and co-sector cycles are compared with the rest
(one-sided Mann-Whitney).

Tsuboyama census: per domain, the distinct residue-position pairs measured as
double mutants with both single mutants and the wild type also measured, and the
subset at least 6 positions apart. Per-allele epistasis uses the Kolchina et al.
error gate ``|ε| > 3 SE`` with SE propagated from the 95 % CIs.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..core.bundle import load_bundle, write_csv
from ..core.records import RunRecord
from ..core.seeds import rng_for
from .common import bundle_sectors

Z95 = 1.959963984540054


def _coupling(bundle: dict) -> np.ndarray:
    for key in ("coupling_apc", "coupling", "matrix"):
        if key in bundle and bundle[key] is not None:
            return np.asarray(bundle[key], dtype=np.float64)
    raise KeyError("no coupling matrix in bundle")


def skempi(results_root: Path, cycles_path: Path, output_root: Path, methods: list[str], *, n_sectors: int = 5,
           threshold: float = 1.5, n_random: int = 5000, seed: int = 0) -> int:
    from scipy.stats import mannwhitneyu, spearmanr

    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate skempi", dict(results_root=results_root, cycles=cycles_path,
                                                          methods=methods, n_random=n_random, seed=seed))
    cycles = json.loads(Path(cycles_path).read_text())["cycles"]
    per_cycle, summary = [], []
    for method in methods:
        coupling, ddg, co_sector, cache = [], [], [], {}
        for cycle in cycles:
            slug = cycle["slug"]
            if slug not in cache:
                try:
                    bundle = load_bundle(results_root, slug, method)
                    matrix = _coupling(bundle)
                    cache[slug] = (matrix, matrix.shape[0], [np.asarray(s, dtype=np.int64)
                                                             for s in bundle_sectors(bundle, n_sectors, threshold)])
                except Exception:  # noqa: BLE001
                    cache[slug] = None
            if cache[slug] is None:
                continue
            matrix, length, sectors = cache[slug]
            i, j = int(cycle["i"]), int(cycle["j"])
            if not (0 <= i < length and 0 <= j < length):
                continue
            value = abs(float(matrix[i, j]))
            shared = int(any(i in set(map(int, s)) and j in set(map(int, s)) for s in sectors))
            coupling.append(value)
            ddg.append(float(cycle["abs_ddgint"]))
            co_sector.append(shared)
            per_cycle.append({"slug": slug, "method": method, "i": i, "j": j,
                              "abs_ddgint": round(float(cycle["abs_ddgint"]), 3), "coupling": round(value, 4),
                              "co_sector": shared})
        n = len(coupling)
        if n < 5:
            summary.append({"method": method, "n_cycles": n, "note": "too_few"})
            continue
        coupling, ddg, co_sector = np.array(coupling), np.array(ddg), np.array(co_sector)
        rho, p = spearmanr(coupling, ddg)
        rng = rng_for(seed, method)
        permuted = np.array([spearmanr(coupling, rng.permutation(ddg))[0] for _ in range(n_random)])
        inside, outside = ddg[co_sector == 1], ddg[co_sector == 0]
        mw = (float(mannwhitneyu(inside, outside, alternative="greater")[1])
              if len(inside) and len(outside) else float("nan"))
        summary.append({"method": method, "n_cycles": n, "spearman_rho": round(float(rho), 3),
                        "spearman_p": round(float(p), 4),
                        "perm_p": round(float((np.sum(np.abs(permuted) >= abs(rho)) + 1) / (n_random + 1)), 4),
                        "n_cosector": int(co_sector.sum()),
                        "mean_ddgint_cosector": round(float(inside.mean()), 3) if len(inside) else "",
                        "mean_ddgint_noncosector": round(float(outside.mean()), 3) if len(outside) else "",
                        "mw_p_cosector_gt": round(mw, 4) if mw == mw else ""})
    write_csv(output_root / "ddgint_by_method.csv", summary, sorted({k for r in summary for k in r}))
    write_csv(output_root / "ddgint_per_sample.csv", per_cycle)
    record.finish("complete", n_cycles_total=len(cycles))
    return 0 if summary else 1


# --------------------------------------------------------------------------- Tsuboyama

def _float(text: str | None) -> float | None:
    if text is None:
        return None
    s = text.strip()
    if not s or s.upper() in {"NA", "NAN", "NONE", "-", "."} or s[0] in "<>":
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def _mutations(text: str) -> list[tuple[int, str]] | None:
    s = (text or "").strip()
    if not s:
        return None
    if s.lower() == "wt":
        return []
    out = []
    for token in s.split(":"):
        token = token.strip()
        if len(token) < 3 or not token[1:-1].isdigit():
            return None
        out.append((int(token[1:-1]), token[-1]))
    return out


def _sd(lo: float | None, hi: float | None) -> float | None:
    if lo is None or hi is None:
        return None
    sd = (hi - lo) / (2.0 * Z95)
    return sd if sd > 0 else None


def tsuboyama_census(csv_path: Path, output_root: Path, n_se: float = 3.0, min_sep: int = 6) -> int:
    """Count distinct testable residue pairs per domain in ``Tsuboyama2023_Dataset2_Dataset3_20230416.csv``."""
    output_root = Path(output_root)
    record = RunRecord(output_root, "evaluate tsuboyama-census", dict(csv=csv_path, n_se=n_se, min_sep=min_sep))
    wt: dict[str, tuple[float, float]] = {}
    singles: dict[str, dict] = defaultdict(dict)
    doubles: dict[str, list] = defaultdict(list)
    n_double_rows = 0
    with Path(csv_path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        for column in ("WT_name", "mut_type", "deltaG"):
            if column not in (reader.fieldnames or []):
                raise SystemExit(f"column {column} missing; expected Tsuboyama2023_Dataset2_Dataset3_20230416.csv")
        lo_col = next(c for c in ("deltaG_95CI_low", "deltaG_95CI_lo") if c in reader.fieldnames)
        hi_col = next(c for c in ("deltaG_95CI_high", "deltaG_95CI_hi") if c in reader.fieldnames)
        for row in reader:
            protein = (row.get("WT_name") or "").strip()
            if not protein:
                continue
            muts = _mutations(row.get("mut_type", ""))
            if muts is None or len(muts) > 2:
                continue
            if len(muts) == 2:
                n_double_rows += 1
            dg, sd = _float(row.get("deltaG", "")), _sd(_float(row.get(lo_col, "")), _float(row.get(hi_col, "")))
            if dg is None or sd is None:
                continue
            if not muts:
                wt[protein] = (dg, sd)
            elif len(muts) == 1:
                singles[protein][muts[0]] = (dg, sd)
            else:
                (pi, ai), (pj, aj) = muts
                if pi == pj:
                    continue
                if pi > pj:
                    pi, ai, pj, aj = pj, aj, pi, ai
                doubles[protein].append((pi, ai, pj, aj, dg, sd))
    by_protein, by_pair = [], []
    for protein in sorted(set(wt) | set(singles) | set(doubles)):
        wild = wt.get(protein)
        single = singles.get(protein, {})
        alleles: dict[tuple[int, int], list[tuple[float, bool]]] = defaultdict(list)
        usable = 0
        for pi, ai, pj, aj, dg_ij, sd_ij in doubles.get(protein, []):
            if wild is None:
                break
            s_i, s_j = single.get((pi, ai)), single.get((pj, aj))
            if s_i is None or s_j is None:
                continue
            eps = dg_ij - s_i[0] - s_j[0] + wild[0]
            se = math.sqrt(sd_ij ** 2 + s_i[1] ** 2 + s_j[1] ** 2 + wild[1] ** 2)
            alleles[(pi, pj)].append((abs(eps), abs(eps) > n_se * se))
            usable += 1
        rows = [{"protein": protein, "pos_i": pi, "pos_j": pj, "sep": pj - pi, "long_range": int(pj - pi >= min_sep),
                 "n_alleles": len(v), "median_abs_epistasis": round(float(np.median([x[0] for x in v])), 4),
                 "n_alleles_epistatic": sum(1 for x in v if x[1]),
                 "frac_alleles_epistatic": round(sum(1 for x in v if x[1]) / len(v), 4)}
                for (pi, pj), v in sorted(alleles.items())]
        by_pair.extend(rows)
        by_protein.append({"protein": protein, "n_singles": len(single), "has_wt": int(wild is not None),
                           "n_doubles": len(doubles.get(protein, [])), "n_doubles_usable": usable,
                           "n_pairs": len(rows), "n_lr_pairs": sum(r["long_range"] for r in rows),
                           "n_alleles_epistatic": sum(r["n_alleles_epistatic"] for r in rows),
                           "max_sep": max((r["sep"] for r in rows), default=0)})
    long_range = [r["n_lr_pairs"] for r in by_protein]
    nonzero = [r["n_lr_pairs"] for r in by_protein if r["n_pairs"] > 0]
    summary = {"n_domains_total": len(by_protein), "n_domains_with_pairs": len(nonzero),
               "n_double_alleles": n_double_rows,
               "n_double_alleles_usable": int(sum(r["n_doubles_usable"] for r in by_protein)),
               "n_pairs_total": int(sum(r["n_pairs"] for r in by_protein)), "n_lr_pairs_total": int(sum(long_range)),
               "lr_pairs_per_domain_median": float(np.median(nonzero)) if nonzero else 0.0,
               "lr_pairs_per_domain_max": int(max(long_range)) if long_range else 0,
               "n_domains_lr_ge10": sum(1 for x in long_range if x >= 10),
               "n_domains_lr_ge20": sum(1 for x in long_range if x >= 20)}
    write_csv(output_root / "census_by_protein.csv", by_protein)
    write_csv(output_root / "census_by_pair.csv", by_pair)
    record.finish("complete", **summary)
    return 0

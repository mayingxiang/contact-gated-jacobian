"""Per-method means and paired comparisons with bootstrap intervals and Wilcoxon tests.

All comparisons are made on a fixed cohort: the sorted list of evaluation units
(assay datasets or panel proteins) that have a finite score for every compared
method. A cohort is identified by the SHA-256 of its JSON-encoded identity list.

Bootstrap: 10,000 resamples of units, percentile 2.5 / 97.5. Each interval uses
its own stream ``rng_for(seed, "canonical", cohort_sha256, metric, grouping, *names)``
where ``names`` is the method, or the two methods of a pair in sorted order, and
``grouping`` is ``"protein"``, ``"class:<class>"`` or an identity grouping. A pair
is computed once in sorted order and reflected for the reverse direction.

Wilcoxon: two-sided ``scipy.stats.wilcoxon`` on the float64 differences (zero
method "wilcox", no continuity correction); P = 1 when every difference is 0.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import combinations

import numpy as np

from ..core.seeds import rng_for

N_BOOT = 10000
SEED = 0


def cohort_hash(identities: list[str]) -> str:
    if identities != sorted(set(identities)):
        raise ValueError("cohort identities must be unique and sorted")
    return hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()


def mean_interval(values: list[float | None], n_boot: int, seed: int, *key: object) -> dict:
    """Mean, median and bootstrap 95 % interval; all None unless every value is finite."""
    finite = [v for v in values if v is not None]
    out = {"n_required": len(values), "n_finite": len(finite), "mean": None, "median": None,
           "ci95_lo": None, "ci95_hi": None}
    if not values or len(finite) != len(values):
        return out
    array = np.asarray(values, dtype=np.float64)
    rng = rng_for(seed, *key)
    means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 256):
        count = min(256, n_boot - start)
        means[start:start + count] = array[rng.randint(0, len(array), (count, len(array)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    out.update(mean=float(array.mean()), median=float(np.median(array)), ci95_lo=float(lo), ci95_hi=float(hi))
    return out


def paired(a: list[float | None], b: list[float | None], n_boot: int, seed: int, *key: object) -> dict:
    """Interval of the mean of ``a - b``, Wilcoxon P and the fraction with ``a > b``."""
    from scipy.stats import wilcoxon

    difference = [x - y if x is not None and y is not None else None for x, y in zip(a, b)]
    out = mean_interval(difference, n_boot, seed, *key)
    out["wilcoxon_p"] = None
    out["fraction_method_gt_ref"] = None
    if difference and out["n_finite"] == len(difference):
        values = np.asarray(difference, dtype=np.float64)
        out["wilcoxon_p"] = 1.0 if np.all(values == 0.0) else float(wilcoxon(values).pvalue)
        out["fraction_method_gt_ref"] = float(np.mean(values > 0.0))
    return out


def ordered_pair(a, b, method: str, reference: str, n_boot: int, seed: int, digest: str, metric: str,
                 grouping: str = "protein") -> dict:
    """``method - reference``, computed in sorted name order and reflected if needed."""
    forward = method < reference
    left, right = (a, b) if forward else (b, a)
    result = paired(left, right, n_boot, seed, "canonical", digest, metric, grouping, *sorted([method, reference]))
    if not forward and result["mean"] is not None:
        result.update(mean=-result["mean"], median=-result["median"],
                      ci95_lo=-result["ci95_hi"], ci95_hi=-result["ci95_lo"])
        result["fraction_method_gt_ref"] = sum(x > y for x, y in zip(a, b)) / len(a)
    return result


def common_cohort(scores: dict[str, dict[str, float | None]], methods: list[str]) -> list[str]:
    """Units with a finite score for every method; ``scores[method][unit]``."""
    units = set.intersection(*(set(scores.get(m, {})) for m in methods)) if methods else set()
    return sorted(u for u in units if all(scores[m].get(u) is not None and np.isfinite(scores[m][u])
                                          for m in methods))


def compare(scores: dict[str, dict[str, float | None]], metric: str, methods: list[str],
            identities: list[str] | None = None, *, metadata: dict[str, dict] | None = None,
            n_boot: int = N_BOOT, seed: int = SEED, label: str = "") -> dict[str, list[dict]]:
    """Method summaries, all pairwise comparisons, per-class pairs and accession-collapsed pairs.

    ``identities`` fixes the cohort; by default the common finite cohort of ``methods``.
    ``metadata[unit]`` may carry ``biological_class``, ``uniprot_accession`` and
    ``dedup_group_id`` (a documented identity for datasets without an accession).
    """
    identities = sorted(identities) if identities is not None else common_cohort(scores, methods)
    digest = cohort_hash(identities)
    base = {"label": label, "metric": metric, "cohort_sha256": digest, "n": len(identities)}
    values = {m: [scores.get(m, {}).get(u) for u in identities] for m in methods}
    method_rows = [{**base, "method": m, **{k: v for k, v in mean_interval(
        values[m], n_boot, seed, "canonical", digest, metric, "protein", m).items() if k != "n_required"}}
        for m in methods]
    pair_rows = []
    for x, y in combinations(sorted(methods), 2):
        for m, r in ((x, y), (y, x)):
            stat = ordered_pair(values[m], values[r], m, r, n_boot, seed, digest, metric)
            pair_rows.append({**base, "method": m, "reference": r,
                              **{k: v for k, v in stat.items() if k != "n_required"}})
    class_rows, group_rows = [], []
    if metadata is not None:
        classes = defaultdict(list)
        groups = {"accession_only": defaultdict(list), "documented_identity": defaultdict(list)}
        missing = {name: [] for name in groups}
        for i, unit in enumerate(identities):
            row = metadata.get(unit, {})
            if row.get("biological_class", "").strip():
                classes[row["biological_class"].strip()].append(i)
            for name, field in (("accession_only", "uniprot_accession"), ("documented_identity", "dedup_group_id")):
                key = row.get(field, "").strip()
                (groups[name][key].append(i) if key else missing[name].append(unit))
        for klass, indices in sorted(classes.items()):
            class_digest = cohort_hash([identities[i] for i in indices])
            for x, y in combinations(sorted(methods), 2):
                for m, r in ((x, y), (y, x)):
                    stat = ordered_pair([values[m][i] for i in indices], [values[r][i] for i in indices], m, r,
                                        n_boot, seed, class_digest, metric, "class:" + klass)
                    class_rows.append({**base, "sample_class": klass, "method": m, "reference": r, **stat})
        for name, members in groups.items():
            names = sorted(members)
            group_digest = cohort_hash(names) if names else digest
            aggregated = {}
            for m in methods:
                means = []
                for g in names:
                    subset = [values[m][i] for i in members[g]]
                    means.append(sum(subset) / len(subset) if all(v is not None for v in subset) else None)
                aggregated[m] = means + [None] * len(missing[name])
            for x, y in combinations(sorted(methods), 2):
                stat = ordered_pair(aggregated[x], aggregated[y], x, y, n_boot, seed, group_digest, metric, name)
                group_rows.append({**base, "grouping": name, "method": x, "reference": y,
                                   "n_groups": len(names), "n_missing_identity": len(missing[name]), **stat})
    return {"methods": method_rows, "pairs": pair_rows, "classes": class_rows, "groups": group_rows,
            "cohort": {**base, "methods": methods, "identities": identities}}

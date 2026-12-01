"""Score the original ESMFold2 contact rule on the paper's locked geometry cohorts."""

from __future__ import annotations

import json
from pathlib import Path

from ..core.bundle import bundle_path, write_csv
from ..core.records import RunRecord, write_json
from ..data.proteingym import sha256
from ..evaluation import functional_sites
from ..stats.paired import cohort_hash, mean_interval, paired
from .benchmark import BASE, ESMFOLD2_SWEEP, GATE, read_scores

METRIC = "enrich_z"
METHODS = [BASE, GATE, *ESMFOLD2_SWEEP]
COMPARISONS = [(f"geometry__{method}_vs_{reference}", method, reference)
               for method in ESMFOLD2_SWEEP for reference in (BASE, GATE)]
# Bundle filenames differ between arms. The scorer and bootstrap streams use
# the historical method names for both arms.
ORIGINAL_BUNDLES = {method: method.replace("esmc_esmfold2gated_", "esmc_esmfold2orig_")
                    for method in ESMFOLD2_SWEEP}


def locked_cohorts(path: Path) -> dict[str, list[str]]:
    payload = json.loads(path.read_text())
    entries = payload if isinstance(payload, list) else payload["cohorts"]
    cohorts = {}
    wanted = {label for label, _, _ in COMPARISONS}
    for entry in entries:
        label = entry.get("label")
        if label not in wanted or entry.get("metric") != METRIC:
            continue
        identities = entry["identities"]
        if (label in cohorts or not isinstance(identities, list) or not identities
                or any(not isinstance(slug, str) or not slug for slug in identities)
                or identities != sorted(set(identities))):
            raise ValueError(f"{path}: invalid or duplicate locked cohort {label}")
        digest = cohort_hash(identities)
        if entry.get("n", len(identities)) != len(identities) or entry.get("sha256", digest) != digest:
            raise ValueError(f"{path}: size or digest does not match locked cohort {label}")
        cohorts[label] = identities
    if missing := sorted(wanted - cohorts.keys()):
        raise ValueError(f"{path}: missing locked geometry cohorts {missing}. "
                         "Use the frozen cohort_manifest.json from the paper's geometry review.")
    return cohorts


def geometry_rows(original: dict, masked: dict, cohorts: dict[str, list[str]], n_boot: int, seed: int) -> list[dict]:
    rows = []
    for label, method, reference in COMPARISONS:
        identities = cohorts[label]
        context = dict(n_cohort=len(identities), cohort_sha256=cohort_hash(identities))
        method_values = {}
        for arm, scores in (("original", original), ("masked", masked)):
            values = []
            for name in (method, reference):
                scores_for_method = scores.get(name, {})
                missing = [slug for slug in identities if scores_for_method.get(slug) is None]
                if missing:
                    raise ValueError(f"{label}: {arm} {name} has no finite scores for "
                                     f"{len(missing)} locked assays, including {', '.join(missing[:5])}")
                values.append([scores_for_method[slug] for slug in identities])
            a, b = values
            method_values[arm] = a
            rows.append(dict(arm=arm, kind="paired", label=label, method=method, reference=reference, **context,
                             **paired(a, b, n_boot, seed, label, METRIC, method, reference)))
            rows.append(dict(arm=arm, kind="method", label=label, method=method, reference="", **context,
                             **mean_interval(a, n_boot, seed, label, METRIC, method)))
        if reference == BASE:
            contrast = "esmfold2_contact_rule"
            rows.append(dict(arm="masked_minus_original", kind="paired", label=contrast, method=method,
                             reference=method, **context, **paired(method_values["masked"], method_values["original"],
                                                                   n_boot, seed, contrast, METRIC, method)))
    return rows


def run(results_root: Path, annotations: Path, metadata: Path, masked_scores: Path, cohort_manifest: Path,
        output: Path, *, n_boot: int, seed: int) -> int:
    if n_boot < 1:
        raise ValueError("Use at least one bootstrap replicate")
    cohorts = locked_cohorts(cohort_manifest)
    methods_by_slug: dict[str, set[str]] = {}
    for label, method, reference in COMPARISONS:
        for slug in cohorts[label]:
            methods_by_slug.setdefault(slug, set()).update((method, reference))
    score_methods = {slug: [method for method in METHODS if method in methods]
                     for slug, methods in sorted(methods_by_slug.items())}
    bundle_paths = [bundle_path(results_root, slug, ORIGINAL_BUNDLES.get(method, method))
                    for slug, methods in score_methods.items() for method in methods]
    missing = [str(path) for path in bundle_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} locked geometry bundles are missing, including {missing[0]}. "
                                "Build the benchmark and original-rule ESMFold2 bundles first.")

    inputs = {str(path): sha256(path)
              for path in (annotations, metadata, masked_scores, cohort_manifest, *bundle_paths)}
    output.mkdir(parents=True)
    record = RunRecord(output, "analysis esmfold2-contact-rule", dict(
        device="cpu", results_root=results_root, n_boot=n_boot, seed=seed, n_sectors=5, threshold=1.5,
        n_random=2000, bundle_methods=ORIGINAL_BUNDLES), inputs=inputs)
    try:
        write_json(output / "geometry_cohorts.json", cohorts)
        original_dir = output / "original"
        status = functional_sites.run(results_root, annotations, metadata, original_dir, METHODS,
                                      n_sectors=5, threshold=1.5, n_random=2000, seed=seed,
                                      bundle_methods=ORIGINAL_BUNDLES, methods_by_slug=score_methods)
        if status:
            raise ValueError("Original-rule enrichment produced no scores for the locked assays")
        original = read_scores(original_dir / "functional_site_per_sample.csv", METRIC)
        rows = geometry_rows(original, read_scores(masked_scores, METRIC), cohorts, n_boot, seed)
        write_csv(output / "geometry_paired_summary.csv", rows)
        for row in rows:
            record.log(split="geometry", **row)
    except (KeyError, OSError, ValueError) as error:
        record.finish("failed", stop_reason=str(error))
        raise
    record.finish("complete", n_assays=len(methods_by_slug), n_comparisons=len(COMPARISONS), n_rows=len(rows))
    return 0

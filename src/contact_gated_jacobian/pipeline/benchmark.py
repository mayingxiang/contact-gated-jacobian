"""The reported comparisons: which scorer, methods, parameters and cohort each one uses.

``run_analysis`` scores one analysis into ``<output_root>/<label>/``;
``summarize`` turns the per-protein scores into method summaries and paired
comparisons on each analysis's common cohort (see :mod:`..stats.paired`) and
checks the cohort against ``data/reported/cohort_hashes.json``.

Paths are taken from a :class:`Layout`, which mirrors the data layout described
in the README.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..core.bundle import as_float, read_csv, write_csv
from ..core.records import RunRecord
from ..stats.paired import compare

BASE, GATE, SCA, OF3, CONTACTS = "esmc", "esmc_of3gated_a5", "sca", "of3", "oracle_of3pred_adj"
PARENTS = [SCA, BASE, CONTACTS, GATE]
TRIO = [SCA, BASE, OF3]
ALPHA_SWEEP = [f"esmc_of3gated_a{t}" for t in ("0p5", "1", "2", "5", "10")]
ESMFOLD2_SWEEP = [f"esmc_esmfold2gated_a{t}" for t in ("0p5", "1", "2", "5", "10")]
LADDER = [BASE, GATE, "cons", "cons_of3gated_a5", "mi", "mi_of3gated_a5", SCA, CONTACTS,
          "dca_of3gated_a5", "mpnn_of3gated_a5", "esmc_attn_of3gated_a5", "sca_of3gated_a5"]
COEVOLUTION = [BASE, GATE, "cons", "cons_of3gated_a5", "mi", "mi_of3gated_a5", SCA, CONTACTS]
REPO_DATA = Path(__file__).resolve().parents[3] / "data"
# The reported intervals of these two comparators were drawn from streams keyed by
# (seed, review label, metric, method); see stats.paired.mean_interval.
LABEL_KEYED_STREAMS = {"mi_of3gated_a5": "mi_vs_parents", "mpnn_of3gated_a5": "mpnn_gated_vs_parents"}
# The reported DMS parents cohort is a fixed assay list: the assays whose uncorrected mean odds ratio was finite
# for all four parent methods in the original (pre-matched) run. That rule gives a different set on the
# released bundles, so the list is read from data/reported/cohort_identities.json instead of being derived.
DMS_PARENTS_COHORT = "6f206b1a47d9ff06f0ee0f5446613d431d4e6cebc0bfdca3a54b4c983ba0e839"
# The Table 1 DMS trio (158 assays) and the gated-conservation DMS comparison (154 assays) were locked the same way.
DMS_TABLE1_COHORT = "a5591f7ecd05352adbf2897996bd5bb22dce61f225601bd3b971783f2d4a4931"
DMS_CONSERVATION_COHORT = "10eb0f924afeb699f40540a37de7ecdac21106edc7c3dd3a2a1dd9b1c3ffe943"
# Alternative definitions of position sensitivity, scored on the same locked cohorts.
DMS_ALTERNATIVE_SENSITIVITY = ("neg_mean_effect", "neg_median_effect", "frac_lowest_quartile")


@dataclass
class Layout:
    """Input locations. ``metadata_csv`` holds the benchmark classes and accessions."""

    proteingym_root: Path
    annotations_dir: Path = REPO_DATA / "annotations"
    metadata_csv: Path = REPO_DATA / "metadata/benchmark_metadata.csv"
    quality_manifest_csv: Path | None = None

    def __post_init__(self):
        self.proteingym_root = Path(self.proteingym_root)
        self.annotations_dir = Path(self.annotations_dir)
        self.metadata_csv = Path(self.metadata_csv)

    @property
    def panels(self) -> dict[str, dict[str, Path]]:
        pg, ann = self.proteingym_root, self.annotations_dir
        return {
            "benchmark": {"results": pg / "results", "metadata": self.metadata_csv,
                          "annotations": ann / "uniprot_functional_sites.json"},
            "heldout": {"results": pg / "results_heldout", "metadata": REPO_DATA / "panels/heldout_metadata.csv",
                        "annotations": ann / "heldout_functional_sites.json"},
            "allostery": {"results": pg / "results_allostery",
                          "metadata": pg / "prepared_inputs_allostery/allostery_metadata.csv",
                          "annotations": ann / "allostery_panel_annotations.json"},
        }

    @property
    def metasheet(self) -> Path:
        return self.proteingym_root / "metasheets/proteingym_inference_metasheet.csv"

    @property
    def quality_manifest(self) -> Path:
        return Path(self.quality_manifest_csv or self.proteingym_root / "structures/structure_quality_manifest.csv")


@dataclass
class Analysis:
    label: str
    panel: str
    axis: str              # functional_sites | dms | structure | coevolution | contiguity | conduit
    methods: list[str]
    metric: str
    cohort_methods: list[str] | None = None
    options: dict = field(default_factory=dict)
    scores_from: str | None = None  # reuse the per-protein scores of another analysis
    locked_cohort: str | None = None  # cohort_sha256 of a fixed assay list in data/reported/cohort_identities.json

    @property
    def cohort(self) -> list[str]:
        return self.cohort_methods or self.methods


def analyses() -> list[Analysis]:
    out = [
        Analysis("curated_parents", "benchmark", "functional_sites", PARENTS, "enrich_z"),
        Analysis("curated_table1", "benchmark", "functional_sites", TRIO, "enrich_z"),
        Analysis("heldout", "heldout", "functional_sites", [BASE, GATE, CONTACTS], "enrich_z"),
        Analysis("orthosteric", "allostery", "functional_sites", [BASE, GATE, CONTACTS], "enrich_z",
                 options={"site_type": "Active site", "n_random": 5000}),
        Analysis("allosteric", "allostery", "functional_sites", [BASE, GATE, CONTACTS], "enrich_z",
                 options={"site_type": "Allosteric", "n_random": 5000}),
        Analysis("binding", "benchmark", "functional_sites", PARENTS, "enrich_z", [BASE, GATE],
                 {"site_type": "Binding site"}),
        Analysis("active", "benchmark", "functional_sites", PARENTS, "enrich_z", [BASE, GATE],
                 {"site_type": "Active site"}),
        Analysis("interface", "benchmark", "functional_sites", PARENTS, "enrich_z", [BASE, GATE],
                 {"site_type": "Interface", "annotations": "pdbe_interface_residues.json"}),
        Analysis("phosphosite", "benchmark", "functional_sites", [BASE, GATE], "enrich_z",
                 options={"annotations": "uniprot_phospho_sites.json"}),
        Analysis("coupling_controls", "benchmark", "functional_sites", LADDER, "enrich_z", [BASE, GATE]),
        Analysis("alpha_controls", "benchmark", "functional_sites",
                 [BASE, *ALPHA_SWEEP, "esmc_of3gated_hard", "esmc_of3gated_shuf_a5", "esmc_of3gated_shuf_hard"],
                 "enrich_z", [BASE, GATE]),
        Analysis("representations", "benchmark", "functional_sites", [*TRIO, "esmc_attn", "esmc_sae", "esmc_louvain"],
                 "enrich_z", TRIO),
        Analysis("sae_rules", "benchmark", "functional_sites",
                 [BASE, "esmc_sae", "esmc_sae_specific", "esmc_sae_peak", "esmc_sae_conc"], "enrich_z"),
        Analysis("gated_sca", "benchmark", "functional_sites", ["sca_selfread", "sca_of3gated_a5", GATE], "enrich_z"),
        Analysis("geometry", "benchmark", "functional_sites", [BASE, GATE, *ESMFOLD2_SWEEP], "enrich_z", [BASE, GATE]),
        Analysis("dms_parents", "benchmark", "dms", PARENTS, "mean_odds_ratio_haldane05",
                 locked_cohort=DMS_PARENTS_COHORT),
        Analysis("dms_parents_all_scored", "benchmark", "dms", PARENTS, "mean_odds_ratio_haldane05",
                 scores_from="dms_parents"),
        Analysis("dms_table1", "benchmark", "dms", TRIO, "mean_odds_ratio_haldane05",
                 locked_cohort=DMS_TABLE1_COHORT),
        Analysis("dms_conservation", "benchmark", "dms", [GATE, "cons_of3gated_a5"], "mean_odds_ratio_haldane05",
                 locked_cohort=DMS_CONSERVATION_COHORT),
        Analysis("structure_parents", "benchmark", "structure", PARENTS + ["esmc_of3gated_shuf_a5"],
                 "mean_density_zscore", PARENTS),
        Analysis("structure_table1", "benchmark", "structure", TRIO, "mean_density_zscore"),
        Analysis("coevolution", "benchmark", "coevolution", COEVOLUTION, "coev_z_long", PARENTS),
        Analysis("coevolution_table1", "benchmark", "coevolution", TRIO, "coev_z_long", TRIO,
                 scores_from="coevolution"),
        Analysis("connectivity_esmfold2", "benchmark", "contiguity", [BASE, GATE, SCA], "lcc_frac_z",
                 options={"graph": "esmfold2"}),
        Analysis("connectivity_experimental", "benchmark", "contiguity", [BASE, GATE, SCA], "lcc_frac_z",
                 options={"graph": "experimental"}),
        Analysis("conduit_of3", "allostery", "conduit", [BASE, GATE, CONTACTS], "bridged", options={"graph": "of3"}),
        Analysis("conduit_esmfold2", "allostery", "conduit", [BASE, GATE, CONTACTS], "bridged",
                 options={"graph": "esmfold2"}),
    ]
    for definition in DMS_ALTERNATIVE_SENSITIVITY:
        out.append(Analysis(f"dms_parents_{definition}", "benchmark", "dms", PARENTS, "mean_odds_ratio_haldane05",
                            options={"sensitivity_method": definition}, locked_cohort=DMS_PARENTS_COHORT))
        out.append(Analysis(f"dms_conservation_{definition}", "benchmark", "dms", [GATE, "cons_of3gated_a5"],
                            "mean_odds_ratio_haldane05", options={"sensitivity_method": definition},
                            locked_cohort=DMS_CONSERVATION_COHORT))
    for threshold in (1.0, 1.25, 1.5, 1.75, 2.0):
        for n in (1, 2, 3, 5, 8, 10):
            out.append(Analysis(f"readout_t{threshold}_n{n}", "benchmark", "functional_sites", [BASE, GATE],
                                "enrich_z", options={"threshold": threshold, "n_sectors": n}))
    return out


OUTPUT_FILES = {"functional_sites": "functional_site_per_sample.csv", "dms": "dms_per_sample.csv",
                "structure": "structural_continuity_summary.csv", "coevolution": "sector_coevolution_summary.csv",
                "contiguity": "sector_connectivity_per_sample.csv", "conduit": "conduit_per_sample.csv"}


def run_analysis(analysis: Analysis, layout: Layout, output_root: Path) -> int:
    from ..evaluation import coevolution, conduit, contiguity, dms, functional_sites, structure

    if analysis.scores_from:
        return 0
    panel = layout.panels[analysis.panel]
    out = Path(output_root) / analysis.label
    options = dict(analysis.options)
    annotations = layout.annotations_dir / options.pop("annotations") if "annotations" in options else panel["annotations"]
    if analysis.axis == "functional_sites":
        return functional_sites.run(panel["results"], annotations, panel["metadata"], out, analysis.methods,
                                    seed=0, **options)
    if analysis.axis == "dms":
        return dms.run(panel["results"], layout.metasheet, out, analysis.methods, stop_on_error=True,
                       sensitivity_method=options.get("sensitivity_method", "mean_abs_effect"))
    if analysis.axis == "structure":
        return structure.run(panel["results"], layout.quality_manifest, layout.metasheet, out, analysis.methods,
                             stop_on_error=True, **options)
    if analysis.axis == "coevolution":
        return coevolution.run(panel["results"], layout.quality_manifest, layout.metasheet, out,
                               analysis.methods, extra_methods=[OF3], stop_on_error=True)
    if analysis.axis == "contiguity":
        return contiguity.run(panel["results"], annotations, panel["metadata"], out, analysis.methods,
                              options["graph"], seed=0)
    if analysis.axis == "conduit":
        return conduit.run(panel["results"], annotations, panel["metadata"], out, analysis.methods,
                           options["graph"], seed=0)
    raise ValueError(analysis.axis)


def read_scores(path: Path, metric: str) -> dict[str, dict[str, float | None]]:
    scores: dict[str, dict[str, float | None]] = {}
    for row in read_csv(path):
        scores.setdefault(row["method"], {})[row["slug"]] = as_float(row.get(metric))
    return scores


def locked_identities(sha256: str, scores: dict[str, dict[str, float | None]], methods: list[str],
                      path: Path = REPO_DATA / "reported/cohort_identities.json") -> list[str]:
    """The fixed assay list stored under ``sha256``; every assay must have a finite score for every method."""
    import math

    from ..stats.paired import cohort_hash

    if not Path(path).exists():
        raise FileNotFoundError(f"cohort identities not found: {path}")
    identities = json.loads(Path(path).read_text()).get(sha256)
    if identities is None:
        raise KeyError(f"cohort {sha256} not in {path}")
    if cohort_hash(identities) != sha256:
        raise ValueError(f"cohort {sha256} in {path} does not hash to its key")
    unscored = sorted(u for u in identities for m in methods
                      if scores.get(m, {}).get(u) is None or not math.isfinite(scores[m][u]))
    if unscored:
        raise ValueError(f"locked cohort {sha256[:12]}: {len(set(unscored))} assays without a finite score "
                         f"for every method of {methods}: {sorted(set(unscored))}")
    return identities


def load_scores(analysis: Analysis, output_root: Path) -> dict[str, dict[str, float | None]]:
    path = Path(output_root) / (analysis.scores_from or analysis.label) / OUTPUT_FILES[analysis.axis]
    return read_scores(path, analysis.metric)


def summarize(output_root: Path, metadata_csv: Path = REPO_DATA / "metadata/benchmark_metadata.csv",
              labels: list[str] | None = None,
              n_boot: int = 10000, seed: int = 0,
              heldout_metadata_csv: Path | None = REPO_DATA / "panels/heldout_metadata.csv") -> int:
    """Method summaries and paired comparisons for every scored analysis.

    ``metadata_csv`` (benchmark assays) and ``heldout_metadata_csv`` supply the
    ``biological_class`` and ``uniprot_accession`` used for per-class and
    per-accession comparisons.
    """
    output_root = Path(output_root)
    record = RunRecord(output_root / "summary", "benchmark summarize",
                       dict(output_root=output_root, n_boot=n_boot, seed=seed, labels=labels))
    expected = json.loads((REPO_DATA / "reported/cohort_hashes.json").read_text())
    from ..stats.paired import common_cohort, mean_interval

    if not Path(metadata_csv).exists():
        raise FileNotFoundError(f"benchmark metadata not found: {metadata_csv}")
    metadata = {"benchmark": {r["slug"]: r for r in read_csv(metadata_csv)},
                "heldout": ({r["slug"]: r for r in read_csv(heldout_metadata_csv)}
                            if heldout_metadata_csv and Path(heldout_metadata_csv).exists() else None)}
    label_keyed = []
    rows = {"methods": [], "pairs": [], "classes": [], "groups": []}
    cohorts, checks = [], []
    for analysis in analyses():
        if labels and analysis.label not in labels:
            continue
        if not (output_root / (analysis.scores_from or analysis.label) / OUTPUT_FILES[analysis.axis]).exists():
            continue
        scores = load_scores(analysis, output_root)
        comparisons = [(analysis.label, analysis.methods, None)]
        for method in analysis.methods:
            for reference in (BASE, GATE):
                if method not in analysis.cohort and reference in analysis.methods and method != reference:
                    comparisons.append((f"{analysis.label}__{method}_vs_{reference}", [reference, method],
                                        [reference, method]))
        for label, methods, cohort_methods in comparisons:
            if analysis.locked_cohort and cohort_methods is None:
                identities = locked_identities(analysis.locked_cohort, scores, analysis.cohort)
            else:
                identities = common_cohort(scores, cohort_methods or analysis.cohort)
            result = compare(scores, analysis.metric, methods, identities, metadata=metadata.get(analysis.panel),
                             n_boot=n_boot, seed=seed, label=label)
            for method in methods:
                if label.startswith("coupling_controls__") and method in LABEL_KEYED_STREAMS:
                    values = [scores[method].get(u) for u in identities]
                    label_keyed.append({"label": label, "method": method, "stream_label": LABEL_KEYED_STREAMS[method],
                                        **mean_interval(values, n_boot, seed, LABEL_KEYED_STREAMS[method],
                                                        analysis.metric, method)})
            for key in rows:
                rows[key].extend(result[key])
            cohorts.append(result["cohort"])
            reference = expected.get(label)
            if reference is not None:
                checks.append({"label": label, "n": len(identities), "reported_n": reference["n"],
                               "cohort_sha256": result["cohort"]["cohort_sha256"],
                               "matches_reported": result["cohort"]["cohort_sha256"] == reference["cohort_sha256"]})
    summary_dir = output_root / "summary"
    write_csv(summary_dir / "method_summary.csv", rows["methods"])
    write_csv(summary_dir / "paired_summary.csv", rows["pairs"])
    write_csv(summary_dir / "class_paired_summary.csv", rows["classes"])
    write_csv(summary_dir / "identity_group_paired_summary.csv", rows["groups"])
    write_csv(summary_dir / "cohort_checks.csv", checks)
    write_csv(summary_dir / "method_summary_label_keyed_streams.csv", label_keyed)
    (summary_dir / "cohorts.json").write_text(json.dumps(cohorts, indent=1) + "\n")
    mismatched = [c["label"] for c in checks if not c["matches_reported"]]
    record.finish("complete" if not mismatched else "complete_with_cohort_mismatches", n_cohorts=len(cohorts),
                  n_checked=len(checks), cohorts_not_matching_reported=mismatched)
    if mismatched:
        print(f"cohorts differing from the reported ones ({len(mismatched)}): {mismatched}; see summary/cohort_checks.csv",
              file=sys.stderr)
    return 1 if mismatched else 0


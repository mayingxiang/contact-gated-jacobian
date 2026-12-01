#!/usr/bin/env bash
# Run the ESMFold2 contact-rule check, then the CPU follow-up analyses.
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash scripts/run_followup.sh esmfold2 /absolute/proteingym-root' \
        '       bash scripts/run_followup.sh analysis /absolute/proteingym-root /absolute/tsuboyama.csv' >&2
    exit 2
}

require_file() {
    if [[ ! -s "$1" ]]; then
        printf 'Required file is missing or empty: %s\n' "$1" >&2
        exit 1
    fi
}

require_original_maps() {
    local panel_root=$1 map
    local masked=("$panel_root"/*/esmfold2/esmfold2_data.npy)
    if [[ ! -f "${masked[0]}" ]]; then
        printf 'No reported-rule ESMFold2 maps under %s. Run the ESMFold2 stage for this set first.\n' "$panel_root" >&2
        exit 1
    fi
    for map in "${masked[@]}"; do
        require_file "${map%/esmfold2/esmfold2_data.npy}/esmfold2_minsep1/esmfold2_minsep1_data.npy"
    done
}

[[ $# -ge 2 ]] || usage
stage=$1
root=$2
case "$stage" in
    esmfold2) [[ $# -eq 2 ]] || usage ;;
    analysis) [[ $# -eq 3 && $3 = /* ]] || usage ;;
    *) usage ;;
esac
[[ $root = /* && -d $root ]] || usage
command -v cgj >/dev/null || { printf '%s\n' 'Activate the environment for this stage with cgj installed.' >&2; exit 1; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

results="$root/results"
analysis="$root/analysis"
benchmark="$analysis/benchmark"
if [[ $stage = esmfold2 ]]; then
    require_file "$benchmark/geometry/functional_site_per_sample.csv"
    cgj model esmfold2 --results-root "$results" --max-length 2000 --min-separation 1
    exit 0
fi

manifest="$root/prepared_inputs/proteingym_samples.csv"
metadata=data/metadata/benchmark_metadata.csv
metasheet="$root/metasheets/proteingym_inference_metasheet.csv"
quality="$root/structures/structure_quality_manifest.csv"
heldout_scores="$benchmark/heldout/functional_site_per_sample.csv"
geometry_scores="$benchmark/geometry/functional_site_per_sample.csv"
geometry_cohorts=data/metadata/geometry_cohort_manifest.json
geometry_output="$analysis/esmfold2_contact_rule"
cohort_summary="$benchmark/summary/cohorts.json"
allostery_metadata="$root/prepared_inputs_allostery/allostery_metadata.csv"
annotations=data/annotations/uniprot_functional_sites.json
allostery_annotations=data/annotations/allostery_panel_annotations.json
heldout_sequences=data/panels/heldout_sequences.json
roster=data/metadata/table_s1_roster.csv
cycles=data/panels/skempi_cycles_mapped.json

for path in "$3" "$manifest" "$metadata" "$metasheet" "$quality" "$heldout_scores" \
    "$geometry_scores" "$geometry_cohorts" "$cohort_summary" "$allostery_metadata" "$annotations" \
    "$allostery_annotations" "$heldout_sequences" "$roster" "$cycles"; do
    require_file "$path"
done
require_original_maps "$results"
require_original_maps "$root/results_allostery"
if [[ -e $geometry_output ]]; then
    printf 'Output already exists: %s. Use a fresh output directory for this analysis.\n' "$geometry_output" >&2
    exit 1
fi

# Preserve the exact assay lists supplied to the shuffle analysis.
cohort_json=$(python - "$cohort_summary" <<'PY'
import json
import sys
from pathlib import Path

cohort_path = Path(sys.argv[1])
try:
    by_label = {row["label"]: row["identities"] for row in json.loads(cohort_path.read_text())}
    cohorts = {axis: by_label[f"{axis}_parents"] for axis in ("curated", "dms", "structure")}
    if any(not identities for identities in cohorts.values()):
        raise ValueError("a Figure 2 cohort is empty")
except (KeyError, ValueError) as error:
    raise SystemExit(f"{cohort_path}: rerun benchmark summarize for the three Figure 2 cohorts: {error}")
print(json.dumps(cohorts))
PY
)
cohorts=$(mktemp "$analysis/shuffle_cohorts.XXXXXX")
printf '%s\n' "$cohort_json" > "$cohorts"

# Score the historical sensitivity with its method names and locked assay lists.
cgj bundles esmfold2-gate --results-root "$results" --contacts esmfold2_minsep1 --prefix esmc_esmfold2orig \
    --alphas 0.5 1 2 5 10
cgj analysis esmfold2-contact-rule --results-root "$results" --annotations "$annotations" --metadata "$metadata" \
    --masked-scores "$geometry_scores" --cohort-manifest "$geometry_cohorts" \
    --n-boot 10000 --seed 0 --output "$geometry_output"
cgj evaluate conduit --results-root "$root/results_allostery" --annotations "$allostery_annotations" \
    --metadata "$allostery_metadata" --graph esmfold2_minsep1 \
    --methods esmc esmc_of3gated_a5 oracle_of3pred_adj --n-sectors 5 --threshold 1.5 --n-random 2000 --seed 0 \
    --output "$analysis/conduit_esmfold2_minsep1"

cgj analysis heldout-homology --heldout-sequences "$heldout_sequences" \
    --selection-sites "$annotations" --roster "$roster" --scores "$heldout_scores" \
    --output "$analysis/heldout_homology.json"

for graph in of3 esmfold2 esmfold2_minsep1; do
    cgj evaluate burial --results-root "$root/results_allostery" --annotations "$allostery_annotations" \
        --metadata "$allostery_metadata" --graph "$graph" --output "$analysis/burial_$graph"
done
cgj evaluate epistasis --results-root "$results" --manifest "$manifest" \
    --metadata "$metadata" --methods esmc_of3gated_a5 --output "$analysis/epistasis"
cgj evaluate skempi --results-root "$root/results_skempi" --cycles "$cycles" \
    --methods esmc esmc_of3gated_a5 oracle_of3pred_adj --output "$analysis/skempi"
cgj evaluate tsuboyama-census --csv "$3" --output "$analysis/tsuboyama"

cgj evaluate contiguity --results-root "$results" --graph esmfold2_minsep1 \
    --annotations "$annotations" --metadata "$metadata" --methods esmc esmc_of3gated_a5 sca \
    --output "$analysis/contiguity_esmfold2_minsep1"
cgj evaluate contact-accuracy --results-root "$results" --quality-manifest "$quality" \
    --subset-scores "$geometry_scores" --output "$analysis/contact_accuracy"

cgj analysis shuffle-audit --results-root "$results" --cohorts "$cohorts" --manifest "$manifest" \
    --metadata "$metadata" --annotations "$annotations" --quality-manifest "$quality" \
    --replicates 100 --output "$analysis/shuffle_audit"

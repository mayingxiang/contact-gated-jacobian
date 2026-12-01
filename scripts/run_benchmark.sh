#!/usr/bin/env bash
# Run one ProteinGym benchmark stage in the environment listed in docs/reproducing.md.
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash scripts/run_benchmark.sh {prepare|esmc|esmfold2|comparators|bundles|benchmark} /absolute/proteingym-root' \
        '       bash scripts/run_benchmark.sh openfold3 /absolute/proteingym-root /absolute/of3_ft3_v1.pt' \
        '       bash scripts/run_benchmark.sh proteinmpnn /absolute/proteingym-root /absolute/ProteinMPNN' >&2
    exit 2
}

require_file() {
    if [[ ! -s "$1" ]]; then
        printf 'Required file is missing or empty: %s\n' "$1" >&2
        exit 1
    fi
}

require_bundle() {
    local root=$1 method=$2
    local paths=("$root"/*/"$method"/"${method}_data.npy")
    if [[ ! -s "${paths[0]}" ]]; then
        printf 'No %s bundles found under %s. Run the stage that writes them first.\n' "$method" "$root" >&2
        exit 1
    fi
}

[[ $# -ge 2 ]] || usage
stage=$1
root=$2
case "$stage" in
    openfold3|proteinmpnn) [[ $# -eq 3 && $3 = /* ]] || usage ;;
    prepare|esmc|esmfold2|comparators|bundles|benchmark) [[ $# -eq 2 ]] || usage ;;
    *) usage ;;
esac
[[ $root = /* && -d $root ]] || usage
command -v cgj >/dev/null || { printf '%s\n' 'Activate the environment for this stage with cgj installed.' >&2; exit 1; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONDONTWRITEBYTECODE=1

manifest="$root/prepared_inputs/proteingym_samples.csv"
results="$root/results"
case "$stage" in
    prepare)
        # SCA and the alignment-column filter; writes the filtered sequences and position maps that
        # the ESM-C and OpenFold3 stages read. 100 shuffled alignments per protein, one worker per CPU.
        cgj data prepare --proteingym-root "$root" --output "$root/prepared_inputs"
        cgj model sca --manifest "$manifest" --results-root "$results" \
            --workers "${CGJ_WORKERS:-$(getconf _NPROCESSORS_ONLN)}"
        ;;
    esmc)
        require_file "$manifest"
        cgj model esmc --manifest "$manifest" --results-root "$results" --device cuda
        ;;
    openfold3)
        require_file "$manifest"
        require_file "$3"
        require_file configs/openfold3_runner.yml
        cgj model openfold3 --manifest "$manifest" --results-root "$results" \
            --runner-yaml configs/openfold3_runner.yml --checkpoint "$3"
        ;;
    esmfold2)
        require_bundle "$results" esmc
        cgj model esmfold2 --results-root "$results" --max-length 2000
        ;;
    comparators)
        # ESM-C attention and the sparse autoencoder (SAE), in the ESM-C environment.
        require_bundle "$results" esmc
        cgj model attention --results-root "$results"
        cgj model sae --results-root "$results" --output "$root/analysis/sae"
        cgj model sae-rules --results-root "$results" --sae "$root/analysis/sae/sae.pt"
        ;;
    proteinmpnn)
        # The reported ProteinMPNN comparator covers the 136 assays listed in data/comparators/mpnn_slugs.txt.
        weights="$3/vanilla_model_weights/v_48_020.pt"
        require_bundle "$results" of3
        require_file data/comparators/mpnn_slugs.txt
        require_file "$3/protein_mpnn_utils.py"
        require_file "$weights"
        export PYTHONPATH="$3${PYTHONPATH:+:$PYTHONPATH}"
        cgj model proteinmpnn --results-root "$results" --weights "$weights" \
            --slugs-file data/comparators/mpnn_slugs.txt
        ;;
    bundles)
        # Contact graphs, gates and comparator couplings (CPU). Order matters: the gates need the contact
        # graph; the shuffled control draws from one RandomState(0) over the proteins in sorted order.
        for method in esmc of3 esmfold2 esmc_attn; do
            require_bundle "$results" "$method"
        done
        mpnn=("$results"/*/mpnn/mpnn_msa.npy)
        require_file "${mpnn[0]}"
        require_file "$root/structures/structure_quality_manifest.csv"
        cgj bundles contact-graph --results-root "$results"
        cgj bundles esmc-readout --results-root "$results"
        cgj bundles gate --results-root "$results" --alphas 0.5 1 2 5 10 --shuffle-control --shuffle-seed 0
        cgj bundles esmfold2-gate --results-root "$results"
        cgj bundles comparators --results-root "$results"
        cgj bundles proteinmpnn --results-root "$results"
        cgj bundles gate --results-root "$results" --base esmc_attn --alphas 5 --no-hard --convention standard
        cgj bundles louvain --results-root "$results"
        cgj bundles experimental-graph --results-root "$results" \
            --quality-manifest "$root/structures/structure_quality_manifest.csv"
        ;;
    benchmark)
        # Score every reported comparison and summarize (CPU).
        require_file "$manifest"
        cgj data metasheet --manifest "$manifest" --results-root "$results" \
            --metadata data/metadata/benchmark_metadata.csv \
            --methods sca esmc of3 oracle_of3pred_adj esmc_of3gated_a5 esmc_of3gated_shuf_a5 cons cons_of3gated_a5 \
            mi mi_of3gated_a5 \
            --output "$root/metasheets/proteingym_inference_metasheet.csv"
        cgj benchmark run --proteingym-root "$root" --output "$root/analysis/benchmark"
        cgj benchmark summarize --output "$root/analysis/benchmark" --metadata data/metadata/benchmark_metadata.csv
        ;;
esac

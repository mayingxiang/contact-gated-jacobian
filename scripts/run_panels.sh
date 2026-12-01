#!/usr/bin/env bash
# Run one independent-panel stage in the environment listed in docs/reproducing.md.
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash scripts/run_panels.sh {prepare|esmc|openfold3|esmfold2|bundles} /absolute/proteingym-root [of3-checkpoint]' >&2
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
        printf 'No %s bundles found under %s. Complete model inference for this panel first.\n' "$method" "$root" >&2
        exit 1
    fi
}

[[ $# -ge 2 ]] || usage
stage=$1
root=$2
case "$stage" in
    openfold3) [[ $# -eq 3 && $3 = /* ]] || usage ;;
    prepare|esmc|esmfold2|bundles) [[ $# -eq 2 ]] || usage ;;
    *) usage ;;
esac
[[ $root = /* && -d $root ]] || usage
command -v cgj >/dev/null || { printf '%s\n' 'Activate the environment for this stage with cgj installed.' >&2; exit 1; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

panels=(heldout allostery skempi)
sequence_files=(heldout_sequences.json allostery_panel_sequences.json skempi_sequences.json)
case "$stage" in
    prepare)
        for file in "${sequence_files[@]}"; do
            require_file "data/panels/$file"
        done
        for index in "${!panels[@]}"; do
            panel=${panels[$index]}
            inputs="$root/prepared_inputs_$panel"
            cgj data panel-inputs --sequences "data/panels/${sequence_files[$index]}" \
                --inputs-root "$inputs" --metadata-out "$inputs/${panel}_metadata.csv"
        done
        ;;
    esmc|openfold3)
        for panel in "${panels[@]}"; do
            require_file "$root/prepared_inputs_$panel/panel_samples.csv"
        done
        if [[ $stage = openfold3 ]]; then
            require_file "$3"
            require_file configs/openfold3_runner.yml
        fi
        for panel in "${panels[@]}"; do
            manifest="$root/prepared_inputs_$panel/panel_samples.csv"
            results="$root/results_$panel"
            if [[ $stage = esmc ]]; then
                cgj model esmc --manifest "$manifest" --results-root "$results" --device cuda
            else
                cgj model openfold3 --manifest "$manifest" --results-root "$results" \
                    --runner-yaml configs/openfold3_runner.yml --checkpoint "$3"
            fi
        done
        ;;
    esmfold2)
        require_bundle "$root/results_allostery" esmc
        for min_separation in 4 1; do
            cgj model esmfold2 --results-root "$root/results_allostery" \
                --max-length 2000 --min-separation "$min_separation"
        done
        ;;
    bundles)
        for panel in "${panels[@]}"; do
            require_bundle "$root/results_$panel" esmc
            require_bundle "$root/results_$panel" of3
        done
        for panel in "${panels[@]}"; do
            results="$root/results_$panel"
            cgj bundles contact-graph --results-root "$results"
            if [[ $panel = skempi ]]; then
                cgj bundles esmc-readout --results-root "$results" --convention retained_diagonal
                cgj bundles gate --results-root "$results" --alphas 5 --convention standard
            else
                cgj bundles esmc-readout --results-root "$results" --convention jacobian
                cgj bundles gate --results-root "$results" --alphas 5 --convention jacobian
            fi
        done
        ;;
esac

# Reproducing the paper

This page gives the full instructions for reproducing the paper's benchmark and
checking the results, outlined in the [README](../README.md#reproducing-the-paper).
Run all commands from the repository root. The model stages need a CUDA GPU, and
some steps need internet access (marked below). Checking results against the
values in `data/reported/` needs neither. Run times were not recorded.

## Model environments

The models need conflicting package versions, so use a separate environment for
each row. The analysis and ESM-C rows can share one. Install extras only where
shown: `.[models]` pins `esm` 3.2.3, which would replace the `esm` 3.3.0 that
ESMFold2 needs.

| Environment | Install | Model weights |
|---|---|---|
| Analysis | `python -m pip install -e .` | None |
| ESM-C | `python -m pip install -e ".[models]"` (`esm` 3.2.3, `torch`, `biotite`) | `esmc_600m`, downloaded on first use |
| OpenFold3 | [OpenFold3](https://github.com/aqlaboratory/openfold-3) 0.3.1 (`python -m pip install openfold3==0.3.1`, see its installation guide), with `cuequivariance` (used by `configs/openfold3_runner.yml`) and `run_openfold` on `PATH`, then `python -m pip install -e .` | `of3_ft3_v1.pt` (below) |
| ESMFold2 | Biohub [`esm`](https://github.com/biohub/esm) 3.3.0, `biotite`, CUDA PyTorch and a `transformers` build that provides `transformers.models.esmfold2` (see the [ESMFold2 model card](https://huggingface.co/biohub/ESMFold2)), then `python -m pip install -e .` | `biohub/ESMFold2`, downloaded on first use |
| ProteinMPNN | `python -m pip install -e ".[mpnn]"` (`torch`, `biotite`) and a checkout of [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | `vanilla_model_weights/v_48_020.pt` in the checkout |

`setup_openfold` in OpenFold3 0.3.1 downloads the checkpoint `of3_ft3_v1.pt`
(2,288,027,095 bytes). It can also be fetched with
`aws s3 cp s3://openfold/openfold3_params/of3_ft3_v1.pt . --no-sign-request`.
The ESM-C and ESMFold2 weights download from the Hugging Face Hub on first use,
into its cache (`HF_HOME`, by default `~/.cache/huggingface`). If your GPU machine
has no internet access, download them on one that does and copy the cache over.
The package versions used for the paper and the checksums of the model files are
under [Reported environment versions and checksums](#reported-environment-versions-and-checksums).

## Setup

Create a working directory and set its absolute path and that of the OpenFold3
checkpoint in every shell you use for the steps below.

```bash
export ROOT=/absolute/path/to/proteingym
export OF3_CHECKPOINT=/absolute/path/to/of3_ft3_v1.pt
mkdir -p "$ROOT"
```

Download `DMS_ProteinGym_substitutions.zip` (deep mutational scanning, DMS) and
`DMS_msa_files.zip` (alignments) from
[ProteinGym v1.3](https://zenodo.org/records/15293562). Extract them so that the
CSVs sit directly in `$ROOT/DMS_ProteinGym_substitutions/` and the alignments
directly in `$ROOT/DMS_msa_files/`, with no extra nested folder.

In the analysis environment, verify the substitution files. The command writes
`$ROOT/analysis/release_check/per_file_sha256.csv` and exits with an error if any
file is missing, extra, or differs in size or checksum.

```bash
cgj data verify-proteingym --data-dir "$ROOT/DMS_ProteinGym_substitutions" --output "$ROOT/analysis/release_check"
```

Then fetch the experimental structures listed in
`data/metadata/structure_quality_manifest.csv` from RCSB PDB (needs internet
access). The command writes a copy of the manifest with local paths to
`$ROOT/structures/structure_quality_manifest.csv`. It exits with an error if a
usable structure fails to download or its chain does not match. The
`download_status` and `chain_residues_match` columns show which.

```bash
cgj data fetch-listed-structures --proteingym-root "$ROOT"
```

The last follow-up analysis also needs `Tsuboyama2023_Dataset2_Dataset3_20230416.csv`
from the [`Processed_K50_dG_datasets.zip` archive](https://zenodo.org/records/7992926).
Extract it anywhere and note its absolute path.

## Run order

Run each stage from the repository root in the environment shown. The commands
run directly on a workstation. On a cluster, wrap them in your scheduler's job
scripts. A stage stops with an error if a stage it depends on has not been run.
GPU stages need a CUDA GPU (the reported runs used A100 GPUs). "Network on first
run" means the stage downloads model weights the first time.

| Stage | Environment | Hardware | Command |
|---|---|---|---|
| 1 | Analysis | CPU | `bash scripts/run_benchmark.sh prepare "$ROOT"` |
| 2 | ESM-C | GPU, network on first run | `bash scripts/run_benchmark.sh esmc "$ROOT"` |
| 3 | OpenFold3 | GPU, network | `bash scripts/run_benchmark.sh openfold3 "$ROOT" "$OF3_CHECKPOINT"` |
| 4 | ESMFold2 | GPU, network on first run | `bash scripts/run_benchmark.sh esmfold2 "$ROOT"` |
| 5 | ESM-C | GPU | `bash scripts/run_benchmark.sh comparators "$ROOT"` |
| 6 | ProteinMPNN | GPU | `bash scripts/run_benchmark.sh proteinmpnn "$ROOT" /absolute/path/to/ProteinMPNN` |
| 7 | Analysis | CPU | `bash scripts/run_benchmark.sh bundles "$ROOT"` |

- Stage 1 prepares the inputs and runs statistical coupling analysis (SCA), one
  worker per CPU. Set `CGJ_WORKERS` to change the number.
- Stages 2 and 3 need only stage 1 and can run at the same time. Stage 3 queries
  the ColabFold MMseqs2 server for alignments.
- Stages 4 and 5 need stage 2. Stage 5 runs ESM-C attention and the sparse
  autoencoder (SAE).
- Stage 6 needs stage 3. It runs on the 136 assays of the reported ProteinMPNN
  comparison, listed in `data/comparators/mpnn_slugs.txt`.
- Stage 7 needs stages 1 to 6 and the structures fetched in **Setup**.

The held-out, allostery and SKEMPI panels are independent of these stages. Run
their stages in order:

| Environment | Hardware | Command |
|---|---|---|
| Analysis | CPU | `bash scripts/run_panels.sh prepare "$ROOT"` |
| ESM-C | GPU, network on first run | `bash scripts/run_panels.sh esmc "$ROOT"` |
| OpenFold3 | GPU, network | `bash scripts/run_panels.sh openfold3 "$ROOT" "$OF3_CHECKPOINT"` |
| ESMFold2 | GPU, network on first run | `bash scripts/run_panels.sh esmfold2 "$ROOT"` |
| Analysis | CPU | `bash scripts/run_panels.sh bundles "$ROOT"` |

When both are finished, score and summarize the benchmark in the analysis
environment:

```bash
bash scripts/run_benchmark.sh benchmark "$ROOT"
```

This writes the metasheet `$ROOT/metasheets/proteingym_inference_metasheet.csv`,
scores every comparison and writes the summary tables to
`$ROOT/analysis/benchmark/summary/`. It exits with an error if any cohort
differs from the reported one. If so, start with `cohort_checks.csv` in that
directory (see [Checking results against the paper](#checking-results-against-the-paper)).
To score only some comparisons, see
[Scoring a subset of comparisons](#scoring-a-subset-of-comparisons).

Then run the two follow-up steps. The reported ESMFold2 contact map excludes pairs
with `|i - j| <= 3`. The paper's original sensitivity analysis used a map that
keeps them (`esmfold2_minsep1`).

1. After the benchmark stage, compute that map for the benchmark proteins in the
   ESMFold2 environment. The script needs the benchmark's
   `$ROOT/analysis/benchmark/geometry/functional_site_per_sample.csv`. It reuses
   the structures saved by stage 4 and needs a GPU only for a protein whose
   structure is missing. The panel ESMFold2 stage already writes both maps for
   the allostery panel.

   ```bash
   bash scripts/run_followup.sh esmfold2 "$ROOT"
   ```

2. In the analysis environment, run the CPU follow-up analyses, including the
   comparison of the two contact rules on the paper's frozen geometry cohort
   (`data/metadata/geometry_cohort_manifest.json`). Pass the absolute path to the
   Tsuboyama CSV. The command stops if `$ROOT/analysis/esmfold2_contact_rule`
   already exists, so remove it before a rerun.

   ```bash
   bash scripts/run_followup.sh analysis "$ROOT" /absolute/path/to/Tsuboyama2023_Dataset2_Dataset3_20230416.csv
   ```

## Checking results against the paper

The benchmark stage writes its summary tables to
`$ROOT/analysis/benchmark/summary/` (the summary directory below).

- **Cohorts.** `cohort_checks.csv` in the summary directory gives, for each
  comparison `label`, your cohort's size and `cohort_sha256` and whether it
  matches the reported cohort (`matches_reported`). To find the assays that
  differ, look up the label in `data/reported/cohort_hashes.json` for the
  reported hash, look up that hash in `data/reported/cohort_identities.json` for
  the reported assays, and compare them with your assays for the label in
  `cohorts.json` in the summary directory. `data/comparators/` lists the assays
  that had a bundle for each comparator method in the reported run.
- **Reported values (in this repository).** `data/reported/reported_values.json`
  holds the reported method means, paired and per-class comparisons, read-out
  coverage and case-study scores. `data/reported/heldout_homology.json` holds the
  held-out homology check. Compare its `best_hits` and `sensitivity` with
  `$ROOT/analysis/heldout_homology.json`.
- **Reference tables (Zenodo).** The
  [Zenodo deposit](https://doi.org/10.5281/zenodo.24730161)'s `method_summary.csv`,
  `method_summary_label_keyed_streams.csv`, `paired_summary.csv` and
  `class_paired_summary.csv` correspond to the files of the same names in your
  summary directory (your files have extra columns). Match rows by `label`,
  `method` and, where present, `reference` and `sample_class`. The deposit's
  `readout_coverage_summary.csv` corresponds to
  `$ROOT/analysis/benchmark/readout_t*/functional_site_by_method.csv`, and its
  `case_study_scores.csv` to the gated ESM-C (`esmc_of3gated_a5`) rows of
  `$ROOT/analysis/benchmark/heldout/functional_site_per_sample.csv`.
- **Gated mutual information (MI) and ProteinMPNN intervals.** Their bootstrap
  intervals are in `method_summary_label_keyed_streams.csv`. They are resampled
  with the random stream the paper used (column `stream_label`), so they differ
  from the intervals for these methods in `method_summary.csv`.

### Fixed DMS cohorts

`dms_parents` (152 assays), `dms_table1` (158) and `dms_conservation` (154) use
fixed assay lists from `data/reported/cohort_identities.json` rather than
deriving their cohorts, and `cgj benchmark summarize` stops if an assay in a list
lacks a score.

- The `dms_parents` list holds the assays whose mean odds ratio without the
  Haldane correction was finite for all four parent methods (SCA, ESM-C, the
  OpenFold3 contact map and the gated ESM-C) in the paper's original run, before
  the read-out was matched across methods. Applied to bundles produced by this
  repository, the same rule also gives 152 assays, but one of them differs from
  the list, so the list is fixed. The other two lists were made the same way.
- `dms_parents_all_scored` reports the same comparison on every assay with a
  finite score for all four methods (193 in the reported run).
- The alternative definitions of position sensitivity are scored as
  `dms_parents_<definition>` and `dms_conservation_<definition>`
  (`neg_mean_effect`, `neg_median_effect`, `frac_lowest_quartile`) on the same
  fixed lists.

## Scoring a subset of comparisons

List the comparison names with `cgj benchmark list` and pass them with
`--labels` to `cgj benchmark run` and then `cgj benchmark summarize`. Use a
separate output directory. `cgj benchmark summarize` overwrites the summary files
in `<output>/summary/` with the requested comparisons only, and the follow-up
analyses need the full summary in `$ROOT/analysis/benchmark/summary/`.

```bash
cgj benchmark run --proteingym-root "$ROOT" --output "$ROOT/analysis/benchmark_subset" --labels <labels>
cgj benchmark summarize --output "$ROOT/analysis/benchmark_subset" --labels <labels>
```

The DMS, structure and coevolution comparisons read the metasheet
`$ROOT/metasheets/proteingym_inference_metasheet.csv`, so create it first, with
the full benchmark stage or the `cgj data metasheet` command in
`scripts/run_benchmark.sh`. Score `coevolution` before summarizing
`coevolution_table1`, and `dms_parents` before summarizing
`dms_parents_all_scored`.

## Output layout

The stages write prepared sequences and position maps under
`$ROOT/prepared_inputs*/` and one result bundle per assay and method under
`$ROOT/results*/`. The benchmark writes per-comparison scores under
`$ROOT/analysis/benchmark/` and the summary tables to
`$ROOT/analysis/benchmark/summary/`. Stage 5 writes the trained SAE to
`$ROOT/analysis/sae/`. The follow-up analyses write
`$ROOT/analysis/heldout_homology.json` and these directories under
`$ROOT/analysis/`: `esmfold2_contact_rule/`, `conduit_esmfold2_minsep1/`,
`burial_of3/`, `burial_esmfold2/`, `burial_esmfold2_minsep1/`, `epistasis/`,
`skempi/`, `tsuboyama/`, `contiguity_esmfold2_minsep1/`, `contact_accuracy/` and
`shuffle_audit/`.

The scripts read the frozen annotation and panel snapshots in `data/annotations/`
and `data/panels/`, including the mapped SKEMPI cycles, so nothing is queried
again from UniProt, PDBe or SKEMPI.

## Reproducibility notes

- The shuffled-contact gate and the epistasis test draw from one random stream
  across assays in sorted order, so a different set of assays changes the draws
  for every later assay. Use the reported assay sets to reproduce them. Other
  seeds are set in the scorers and `src/contact_gated_jacobian/core/seeds.py`.
- SCA used three unseeded random steps: column shuffling, subsampling of
  alignments with more than 10,000 sequences, and sequence reweighting of
  alignments with more than 5,000 sequences (from a 1,000-sequence sample). A
  rerun can give different significant modes, and the alignment-based
  comparators and coevolution scores built from that alignment and its weights
  can differ slightly.
- The reported SAE comparison (`cgj model sae`) and selection rules
  (`cgj model sae-rules`) used one trained checkpoint, `sae.pt`, which is not
  distributed. Stage 5 trains its own with a fixed seed, writes it to
  `$ROOT/analysis/sae/sae.pt` and uses it for both steps, but it may not match the
  reported checkpoint exactly.
- OpenFold3 predictions used server-generated alignments.
- OpenFold3 and experimental contact maps use a Cα distance of at most 8 Å, and
  ESMFold2 maps a distance below 8 Å. All reported maps exclude pairs with
  `|i - j| <= 3`.
- The SKEMPI panel keeps the read-out conventions the paper used for it
  (`retained_diagonal` read-out, `standard` gate) instead of the `jacobian`
  convention of the other panels. ESM-C skips the two SKEMPI sequences containing
  `X` and lists them in `$ROOT/results_skempi/esmc_skipped.json`.
- The `phosphosite` comparison in `method_summary.csv` reproduces the reported
  gated mean (z = −0.31, 43 assays). Its 95 percent bootstrap interval (−0.60 to
  0.01) differs from the reported −0.61 to 0.02 at the second decimal, because the
  reported interval came from an earlier run whose resampling stream is not
  reproduced here.
- Three of the 136 reported ProteinMPNN alignments hold 100 sequences instead of
  256 (`a0a140d2t1_zikv_sourisseau_2019`, `a0a192b1t2_9hiv1_haddox_2018`,
  `a0a1i9geu1_neime_kennouche_2019`), and one of them is in the 50-assay gated
  ProteinMPNN comparison. `cgj model proteinmpnn` samples 256 sequences for every
  assay, so these three couplings differ from the reported ones. Rescoring that
  comparison with a 256-sequence alignment for `a0a192b1t2_9hiv1_haddox_2018`
  gives a mean enrichment z of 1.038 (95 percent interval 0.51 to 1.62),
  unchanged from the reported value at the reported precision.

## Reported environment versions and checksums

Main package versions, read from the cluster environments on 2026-11-25 rather
than recorded at the time of the runs:

- Analysis: Python 3.12.12, NumPy 2.4.1, SciPy 1.17.0, scikit-learn 1.8.0.
- ESM-C: Python 3.12.12, `torch` 2.10.0, `transformers` 4.48.1, `biotite` 1.6.0.
- OpenFold3: Python 3.13.12, `torch` 2.10.0, `deepspeed` 0.18.6, `cuequivariance`
  0.9.0, `biotite` 1.2.0.
- ESMFold2: Python 3.12.13, `torch` 2.12.0, `transformers` 4.57.6, `biotite` 1.6.0.
- ProteinMPNN: Python 3.10.20, `torch` 2.10.0+cu130, NumPy 2.2.6, SciPy 1.15.3,
  scikit-learn 1.7.2, `biopython` 1.86, `networkx` 3.4.2. The reported runs
  converted the OpenFold3 structures to backbone PDB files in the ESM-C
  environment. `cgj model proteinmpnn` does this itself, so its environment needs
  `biotite`.

Checksums (sha256):

- `of3_ft3_v1.pt`: `aedd8f3eb814e3926c8974ef34c9499df224443f173b7e396c97684da6e3eeb6`
- The reported ProteinMPNN checkout has no recorded commit. Its files:
  `protein_mpnn_run.py` `61f2c519a7f73fa12da9eb90da97b97ec2f8d5f31d42605639c7600cbd321cbe`,
  `protein_mpnn_utils.py` `74c8f9b7553422a7a0bbd705874844ee103c8926c2c96f154a87e0b824071e1b`,
  `v_48_020.pt` `c9cb4a671d79604111231f8dbfc7c590e06f1197453b7a6854ac6661a642f5bd`.

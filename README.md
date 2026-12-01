# Contact-gated Jacobian

The contact-gated Jacobian combines residue couplings from the ESM-C protein language model with contacts from a protein structure. It takes a protein sequence and a matching structure and reports groups of residues called sectors with and without contact weighting.
[The manuscript link will be added when the preprint is available on bioRxiv.] See [Quick start](#quick-start) to run the tool.

## Installation

From the repository root, create a virtual environment with Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
```

- For the synthetic demo and the benchmark analysis: `python -m pip install -e .`
- To run `cgj protein` on your own protein (ESM-C inference, includes the
  dependencies above): `python -m pip install -e ".[models]"`

## Quick start

Try the gate and sector read-out on a synthetic 120-residue example. It needs no
model weights and runs in seconds on a CPU.

```bash
python examples/synthetic_demo.py
```

It prints two lines, `ungated` and `gated (alpha = 5)`, each giving the sizes of
the five sectors and how many residues of each fall in the planted block.

### Run the method on your own protein

This needs the `.[models]` installation. The inputs are a single-record FASTA of
the 20 standard amino acids and a matching PDB or mmCIF structure. At least half
of the sequence must align to the structure. `--chain` is optional and defaults
to the chain with the most Cα atoms.

The first run downloads the `esmc_600m` weights. ESM-C evaluates all 19
substitutions at every position, so a CUDA GPU (the default) is recommended.
`--device cpu` works but is much slower. With your own files in place of
`protein.fasta` and `protein.cif`:

```bash
cgj protein --sequence-file protein.fasta --structure protein.cif --output out/protein
```

The command prints the sector sizes and writes `sectors.tsv` and `sectors.json`
(sectors with and without contact weighting) to the `--output` directory.
Residue numbers are 1-based positions in the input sequence. The ESM-C Jacobian
is cached in that directory, so a rerun on the same sequence (for example with a
different `--alpha`) skips inference. Reusing the directory for a different
sequence stops with an error. See `cgj protein --help` for options.

## Reproducing the paper

The full instructions are in [docs/reproducing.md](docs/reproducing.md). The
model stages need a CUDA GPU, some steps need internet access, and run times were
not recorded. In outline:

1. **Environments.** Create separate environments for ESM-C, OpenFold3 0.3.1,
   ESMFold2 and ProteinMPNN, because their package versions conflict.
2. **Data.** Set `$ROOT` to a working directory, download the ProteinGym v1.3
   substitutions and alignments into it, and fetch the listed experimental
   structures.
3. **Run.** Run the model and bundle stages of `scripts/run_benchmark.sh` and
   `scripts/run_panels.sh`, then the `benchmark` stage of
   `scripts/run_benchmark.sh`, then `scripts/run_followup.sh`. They run directly on
   a workstation. On a cluster, wrap them in your scheduler's job scripts.
4. **Compare.** Check the cohorts and values against `data/reported/`. This
   step needs no GPU or internet access.

The Zenodo data deposit
([doi:10.5281/zenodo.24730161](https://doi.org/10.5281/zenodo.24730161)) holds one
OpenFold3 structure per protein for the benchmark, held-out, allostery and SKEMPI panels, the sector
assignments with and without contact weighting (`sectors.tsv`) and the paper's
reference summary tables. It holds no result bundles or other intermediate
outputs.

## License and citation

The code and data in this repository are released under the MIT License (see
[`LICENSE`](LICENSE)). Annotations and sequences derived from UniProt, PDBe,
SKEMPI and ProteinGym keep their original terms. Please also cite those sources.
The Zenodo data deposit is released under CC BY 4.0.

The preprint citation will be added on release.

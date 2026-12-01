"""Command-line interface: ``cgj <group> <command> [options]``.

Groups follow the pipeline order:

``protein``    run the method on one protein (sequence + structure)
``data``       ProteinGym inputs, structures, annotations and panels
``model``      ESM-C, SCA, OpenFold3, ESMFold2, ProteinMPNN, attention and SAE
``bundles``    contact graphs, gates and comparator bundles
``evaluate``   the evaluation axes and mechanism tests
``benchmark``  the reported comparisons and their statistics
``analysis``   sensitivity analyses

Run ``cgj <group> --help`` for the commands of a group.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SENSITIVITY_CHOICES = ("mean_abs_effect", "neg_mean_effect", "neg_median_effect", "frac_lowest_quartile")


def _slugs(results_root: Path, method: str, only: list[str] | None, only_file: Path | None = None) -> list[str]:
    """Proteins with a ``method`` bundle, optionally restricted to listed slugs (``--slugs`` / ``--slugs-file``)."""
    from .pipeline.bundles import slugs_with

    wanted = set(only or [])
    if only_file:
        listed = {line.strip() for line in Path(only_file).read_text().splitlines() if line.strip()}
        if not listed:
            raise ValueError(f"{only_file} lists no proteins")
        wanted |= listed
    slugs = slugs_with(results_root, method)
    if only_file:
        missing = sorted(wanted - set(slugs))
        if missing:
            raise FileNotFoundError(f"listed proteins without a {method} bundle: {missing[:10]}")
    return [s for s in slugs if not wanted or s in wanted]


def _each(results_root: Path, method: str, only, function, label: str, **kwargs) -> int:
    """Apply ``function(results_root, slug, **kwargs)`` to every protein with ``method``; print status counts."""
    counts: dict[str, int] = {}
    for slug in _slugs(results_root, method, only):
        status = function(results_root, slug, **kwargs)
        counts[status] = counts.get(status, 0) + 1
    print(json.dumps({label: counts}, indent=1))
    return 0 if counts.get("ok") or counts.get("ok_empty") else 1


def _manifest_rows(manifest: Path, only: list[str] | None) -> list[dict]:
    from .core.bundle import read_csv

    rows = [r for r in read_csv(manifest) if r.get("status", "ready") == "ready"]
    return [r for r in rows if not only or r["slug"] in only]


# --------------------------------------------------------------------------- protein

def cmd_protein(a) -> int:
    from .core.structure import read_sequence_file
    from .protein import run

    sequence = a.sequence or read_sequence_file(a.sequence_file)
    summary = run(sequence, a.structure, a.output, chain=a.chain, alpha=a.alpha, n_sectors=a.n_sectors,
                  threshold=a.threshold, device=a.device)
    for name, sectors in summary["sectors"].items():
        print(f"{name}: " + "; ".join(f"sector {k} ({len(s)} residues)" for k, s in enumerate(sectors, 1)))
    print(f"wrote {Path(a.output) / 'sectors.json'}")
    return 0


# --------------------------------------------------------------------------- data

def cmd_data(a) -> int:
    from .data import annotations, panels, proteingym, structures

    if a.command == "verify-proteingym":
        return proteingym.verify_release(a.data_dir, a.checksums, a.output)
    if a.command == "prepare":
        print(proteingym.prepare(a.proteingym_root, a.output, a.msa_root, a.datasets))
    elif a.command == "metadata":
        print(proteingym.sample_metadata(a.manifest, a.output, a.cache_dir, use_network=not a.offline))
    elif a.command == "metasheet":
        print(proteingym.metasheet(a.manifest, a.results_root, a.output, a.methods, a.metadata))
    elif a.command == "fetch-structures":
        print(structures.fetch(a.metadata, a.output, a.cache_dir))
    elif a.command == "fetch-listed-structures":
        root = Path(a.proteingym_root)
        out, problems = structures.fetch_listed(a.manifest, root / "structures", a.inputs_root or root / "prepared_inputs",
                                                a.output or root / "structures/structure_quality_manifest.csv")
        print(out)
        if problems:
            print(f"{problems} usable structures could not be downloaded or differ from the listed chain; "
                  "see download_status and chain_residues_match", file=sys.stderr)
            return 1
    elif a.command == "structure-quality":
        print(structures.quality(a.structure_manifest, a.inputs_root, a.output))
    elif a.command == "fetch-sites":
        print(annotations.uniprot_sites(a.metadata, a.output, kind=a.kind))
    elif a.command == "fetch-interfaces":
        print(annotations.pdbe_interfaces(a.functional_sites, a.output))
    elif a.command == "panel-inputs":
        print(panels.panel_inputs(a.sequences, a.inputs_root, a.metadata_out))
    elif a.command == "build-heldout":
        from .core.bundle import read_csv

        excluded = {r.get("uniprot_accession", "") for r in read_csv(a.benchmark_metadata)}
        excluded |= {r["uniprot_acc"] for r in json.loads(Path(a.allostery_sequences).read_text()).values()}
        print(panels.build_heldout(a.output, excluded - {""}))
    elif a.command == "build-allostery":
        print(panels.build_allostery(a.curation, a.output))
    elif a.command == "skempi-cycles":
        print(panels.skempi_cycles(a.skempi_csv, a.output))
    elif a.command == "skempi-panel":
        print(panels.skempi_panel(a.cycles, a.sequences_out, a.mapped_out))
    return 0


# --------------------------------------------------------------------------- model

def cmd_model(a) -> int:
    from .core.bundle import read_csv
    from .core.structure import read_sequence_file

    if a.command == "sca":
        from .models import sca

        for row in _manifest_rows(a.manifest, a.slugs):
            slug = row["slug"]
            sca.run(slug, read_sequence_file(row["sequence_file"]), row["msa_file"], Path(a.results_root) / slug / "sca",
                    workers=a.workers, filtered_dir=Path(row.get("data_dir") or Path(row["sequence_file"]).parent))
        return 0
    if a.command == "esmc":
        from .models import esmc

        skipped = []
        for row in _manifest_rows(a.manifest, a.slugs):
            slug = row["slug"]
            directory = Path(row.get("data_dir") or Path(row["sequence_file"]).parent)
            sequence = read_sequence_file(directory / f"{slug}_filtered_sequence.txt")
            invalid = sorted(set(sequence) - set(esmc.AMINO_ACIDS))
            if invalid:  # e.g. an unresolved residue X in a PDB-derived sequence
                skipped.append({"slug": slug, "reason": f"non-standard residues {''.join(invalid)}"})
                continue
            pmap = np.array(json.loads((directory / f"{slug}_filtered_position_map.json").read_text())["indices"])
            esmc.run(sequence, Path(a.results_root) / slug / "esmc", device=a.device, position_map=pmap,
                     canonical_sequence=read_sequence_file(row["sequence_file"]), name=slug)
        Path(a.results_root).mkdir(parents=True, exist_ok=True)
        (Path(a.results_root) / "esmc_skipped.json").write_text(
            json.dumps({"requested": sorted(a.slugs) if a.slugs else "all", "skipped": skipped}, indent=1) + "\n")
        if skipped:
            print(f"skipped {len(skipped)} sequences with non-standard residues: {[r['slug'] for r in skipped]}")
        return 0
    if a.command == "openfold3":
        from .models import openfold3

        for row in _manifest_rows(a.manifest, a.slugs):
            slug = row["slug"]
            directory = Path(row.get("data_dir") or Path(row["sequence_file"]).parent)
            sequence = read_sequence_file(directory / f"{slug}_filtered_sequence.txt")
            pmap = np.array(json.loads((directory / f"{slug}_filtered_position_map.json").read_text())["indices"])
            run_dir = Path(a.results_root) / slug / "of3"
            if not any(run_dir.glob("**/*_latent_output.pt")):
                if a.checkpoint is None:
                    raise SystemExit(f"{slug} has no OpenFold3 prediction yet; pass --checkpoint to predict it")
                query = openfold3.write_query(slug, sequence, directory / f"{slug}_query.json",
                                              directory / f"{slug}_of3_input.a3m")
                openfold3.predict(query, run_dir, a.runner_yaml, a.checkpoint)
            openfold3.run(slug, run_dir, sequence, run_dir, pmap, read_sequence_file(row["sequence_file"]))
        return 0
    if a.command == "openfold3-msa-check":
        print(json.dumps(__import__("contact_gated_jacobian.models.openfold3", fromlist=["x"]).msa_provenance(a.run_dir),
                         indent=1))
        return 0
    if a.command == "esmfold2":
        from .models import esmfold2

        method = esmfold2.method_name(a.min_separation)
        model, rows = None, []
        for slug in _slugs(a.results_root, "esmc", a.slugs):
            out = Path(a.results_root) / slug / method
            if (out / f"{method}_data.npy").exists() and not a.overwrite:
                continue
            esmc = np.load(Path(a.results_root) / slug / "esmc" / "esmc_data.npy", allow_pickle=True).item()
            sequence = esmc["sequence"]
            if len(sequence) > a.max_length:
                rows.append({"slug": slug, "status": "too_long", "length": len(sequence)})
                continue
            saved = esmfold2.saved_model(Path(a.results_root) / slug)
            if saved is not None:  # the structure is already folded under the other contact rule
                mmcif = saved.read_text()
                contacts, length = esmfold2.contacts_from_mmcif(mmcif, min_separation=a.min_separation)
                plddt = esmfold2.saved_plddt(Path(a.results_root) / slug)
            else:
                model = model or esmfold2.load_model()
                contacts, length, plddt, mmcif = esmfold2.fold(model, sequence, min_separation=a.min_separation)
            if length != len(sequence):
                rows.append({"slug": slug, "status": "length_mismatch"})
                continue
            esmfold2.write_bundle(out, contacts, sequence, esmc.get("position_map"), plddt, a.min_separation, mmcif,
                                  method=method)
            rows.append({"slug": slug, "status": "ok", "length": length, "plddt": round(plddt, 3)})
        print(json.dumps(rows[-5:], indent=1))
        return 0
    if a.command == "proteinmpnn":
        from .core.structure import find_openfold3_model
        from .models import proteinmpnn

        for slug in _slugs(a.results_root, "of3", a.slugs, getattr(a, "slugs_file", None)):
            model = find_openfold3_model(a.results_root, slug)
            if model is None:
                continue
            out = Path(a.results_root) / slug / "mpnn"
            proteinmpnn.cif_to_pdb(model, out / "backbone.pdb")
            msa, sequences, meta = proteinmpnn.sample_alignment(out / "backbone.pdb", a.weights, device=a.device)
            proteinmpnn.write_alignment(out, msa, sequences, meta)
        return 0
    if a.command in ("attention", "sae", "sae-rules"):
        return _esmc_representations(a)
    raise ValueError(a.command)


def _esmc_representations(a) -> int:
    from .core.bundle import position_map, save_bundle
    from .models import esmc
    from .pipeline.bundles import readout_bundle

    model = esmc.load_model(device=a.device)
    slugs = _slugs(a.results_root, "esmc", a.slugs, a.slugs_file)
    if a.command == "attention":
        from .models.esmc_attention import attention_coupling

        for slug in slugs:
            base = np.load(Path(a.results_root) / slug / "esmc" / "esmc_data.npy", allow_pickle=True).item()
            if len(base["sequence"]) > 1024:
                continue
            attention, n_layers = attention_coupling(model, base["sequence"], a.device)
            save_bundle(Path(a.results_root) / slug / "esmc_attn", "esmc_attn",
                        readout_bundle(attention, base, convention="standard"),
                        {"method": "esmc_attn", "n_attention_layers": n_layers})
        return 0
    import torch

    from .models import esmc_sae as sae

    if a.command == "sae-rules":
        autoencoder, mean, std, layer = sae.load(a.sae, device=a.device)
        for slug in slugs:
            base = np.load(Path(a.results_root) / slug / "esmc" / "esmc_data.npy", allow_pickle=True).item()
            if not base.get("sequence") or len(base["sequence"]) > sae.MAX_LENGTH:
                continue
            x = sae.layer_representation(model, base["sequence"], layer=layer, device=a.device)
            if x.shape[0] != len(base["sequence"]):
                continue
            z = sae.encode(autoencoder, (x - mean) / std, device=a.device)
            for name, rule in sae.SELECTION_RULES.items():
                sectors, features = sae.rule_sectors(z, n_sectors=sae.N_SECTORS, **rule)
                save_bundle(Path(a.results_root) / slug / name, name, {
                    "eigenvectors": np.asarray(base["eigenvectors"], dtype=np.float32),
                    "eigenvalues": np.asarray(base["eigenvalues"], dtype=np.float32), "sequence": base["sequence"],
                    "canonical_sequence": base.get("canonical_sequence", base["sequence"]),
                    "position_map": position_map(base), "precomputed_sectors": [s.tolist() for s in sectors]},
                    {"method": name, "strategy": rule["strategy"], "layer": layer, "feature_ids": features,
                     "sector_sizes": [len(s) for s in sectors]})
        return 0

    representations, templates = {}, {}
    for slug in slugs:
        base = np.load(Path(a.results_root) / slug / "esmc" / "esmc_data.npy", allow_pickle=True).item()
        if not base.get("sequence") or len(base["sequence"]) > sae.MAX_LENGTH:
            continue
        representations[slug] = sae.layer_representation(model, base["sequence"], device=a.device)
        templates[slug] = base
    pooled = np.concatenate(list(representations.values()), axis=0).astype(np.float32)
    mean, std = pooled.mean(axis=0), pooled.std(axis=0) + 1e-6
    autoencoder, stats = sae.train((pooled - mean) / std, sae.EXPANSION * pooled.shape[1], device=a.device)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": autoencoder.state_dict(), "mean": mean, "std": std, "layer": sae.LAYER,
                "d_model": int(pooled.shape[1]), "n_features": sae.EXPANSION * int(pooled.shape[1]), "k": sae.K},
               Path(a.output) / "sae.pt")
    (Path(a.output) / "sae_stats.json").write_text(json.dumps({"n_residues": int(pooled.shape[0]),
                                                                "n_proteins": len(representations), **stats}, indent=2))
    for slug, x in representations.items():
        sectors, features = sae.feature_sectors(autoencoder, (x - mean) / std, device=a.device)
        base = templates[slug]
        save_bundle(Path(a.results_root) / slug / "esmc_sae", "esmc_sae", {
            "eigenvectors": np.asarray(base["eigenvectors"], dtype=np.float32),
            "eigenvalues": np.asarray(base["eigenvalues"], dtype=np.float32), "sequence": base["sequence"],
            "canonical_sequence": base.get("canonical_sequence", base["sequence"]), "position_map": position_map(base),
            "precomputed_sectors": [s.tolist() for s in sectors]}, {"method": "esmc_sae", "feature_ids": features})
    return 0


# --------------------------------------------------------------------------- bundles

def cmd_bundles(a) -> int:
    from .pipeline import bundles

    root = Path(a.results_root)
    if a.command == "contact-graph":
        return _each(root, "of3", a.slugs, bundles.contact_graph_bundles, "contact_graph")
    if a.command == "esmc-readout":
        return _each(root, "esmc", a.slugs, bundles.esmc_bundle_matched, "esmc_readout", convention=a.convention)
    if a.command == "gate":
        rng = np.random.RandomState(a.shuffle_seed) if a.shuffle_control else None
        return _each(root, a.base, a.slugs, bundles.of3_gated_bundles, "gate", alphas=a.alphas, hard=not a.no_hard,
                     shuffle_rng=rng, base_method=a.base, prefix=a.prefix or f"{a.base}_of3gated",
                     convention=a.convention)
    if a.command == "esmfold2-gate":
        return _each(root, a.contacts, a.slugs, bundles.esmfold2_gated_bundles, "esmfold2_gate", alphas=a.alphas,
                     contacts_method=a.contacts, prefix=a.prefix or "esmc_esmfold2gated")
    if a.command == "comparators":
        return _each(root, "sca", a.slugs, bundles.alignment_comparator_bundles, "comparators")
    if a.command == "proteinmpnn":
        return _each(root, "oracle_of3pred_adj", a.slugs, bundles.proteinmpnn_bundles, "proteinmpnn")
    if a.command == "louvain":
        from .comparators.louvain import louvain_bundle

        return _each(root, "esmc", a.slugs, louvain_bundle, "louvain")
    if a.command == "experimental-graph":
        from .core.bundle import read_csv

        statuses = [bundles.experimental_graph_bundle(root, row)[0] for row in read_csv(a.quality_manifest)
                    if row.get("structure_source") in ("pdb_from_dataset_id", "uniprot_pdb")
                    and (not a.slugs or row["slug"] in a.slugs)]
        print({s: statuses.count(s) for s in set(statuses)})
        return 0
    raise ValueError(a.command)


# --------------------------------------------------------------------------- evaluate

def cmd_evaluate(a) -> int:
    from .evaluation import (burial, coevolution, conduit, contact_accuracy, contiguity, dms, double_mutant_cycles,
                             epistasis, functional_sites, structure)

    if a.command == "functional-sites":
        return functional_sites.run(a.results_root, a.annotations, a.metadata, a.output, a.methods,
                                    n_sectors=a.n_sectors, threshold=a.threshold, n_random=a.n_random,
                                    seed=a.seed, site_type=a.site_type)
    if a.command == "dms":
        return dms.run(a.results_root, a.metasheet, a.output, a.methods, n_sectors=a.n_sectors,
                       threshold=a.threshold, sensitivity_method=a.sensitivity)
    if a.command == "structure":
        return structure.run(a.results_root, a.quality_manifest, a.metasheet, a.output, a.methods,
                             n_sectors=a.n_sectors, threshold=a.threshold)
    if a.command == "coevolution":
        return coevolution.run(a.results_root, a.quality_manifest, a.metasheet, a.output, a.methods,
                               extra_methods=a.extra_methods, n_sectors=a.n_sectors, threshold=a.threshold)
    if a.command == "contiguity":
        return contiguity.run(a.results_root, a.annotations, a.metadata, a.output, a.methods, a.graph,
                              n_sectors=a.n_sectors, threshold=a.threshold)
    if a.command == "conduit":
        return conduit.run(a.results_root, a.annotations, a.metadata, a.output, a.methods, a.graph,
                           n_sectors=a.n_sectors, threshold=a.threshold, n_random=a.n_random, seed=a.seed)
    if a.command == "burial":
        return burial.run(a.results_root, a.annotations, a.metadata, a.output, a.graph)
    if a.command == "epistasis":
        return epistasis.run(a.results_root, a.manifest, a.output, a.methods, metadata_csv=a.metadata,
                             n_sectors=a.n_sectors, threshold=a.threshold)
    if a.command == "skempi":
        return double_mutant_cycles.skempi(a.results_root, a.cycles, a.output, a.methods,
                                           n_sectors=a.n_sectors, threshold=a.threshold)
    if a.command == "tsuboyama-census":
        return double_mutant_cycles.tsuboyama_census(a.csv, a.output)
    if a.command == "contact-accuracy":
        return contact_accuracy.run(a.results_root, a.quality_manifest, a.output, subset_scores=a.subset_scores)
    raise ValueError(a.command)


# --------------------------------------------------------------------------- benchmark / analysis

def cmd_benchmark(a) -> int:
    from .pipeline import benchmark

    if a.command == "list":
        for item in benchmark.analyses():
            print(f"{item.label:<34} {item.panel:<10} {item.axis:<17} {item.metric:<26} {' '.join(item.methods)}")
        return 0
    if a.command in ("run", "summarize") and a.labels:
        known = {item.label for item in benchmark.analyses()}
        unknown = sorted(set(a.labels) - known)
        if unknown:
            raise SystemExit(f"unknown labels {unknown}; 'cgj benchmark list' prints the labels that can be run "
                             "(labels with '__' are written by summarize from their base label)")
    if a.command == "run":
        layout = benchmark.Layout(a.proteingym_root, metadata_csv=a.metadata, quality_manifest_csv=a.quality_manifest)
        status = 0
        for item in benchmark.analyses():
            if a.labels and item.label not in a.labels:
                continue
            status |= benchmark.run_analysis(item, layout, a.output)
        return status
    if a.command == "summarize":
        return benchmark.summarize(a.output, a.metadata, a.labels)
    raise ValueError(a.command)


def cmd_analysis(a) -> int:
    if a.command == "esmfold2-contact-rule":
        from .pipeline import esmfold2_sensitivity

        return esmfold2_sensitivity.run(a.results_root, a.annotations, a.metadata, a.masked_scores,
                                       a.cohort_manifest, a.output, n_boot=a.n_boot, seed=a.seed)
    if a.command == "shuffle-audit":
        from .core.bundle import read_csv
        from .pipeline import shuffle_audit

        cohorts = {axis: sorted(json.loads(Path(a.cohorts).read_text())[axis]) for axis in shuffle_audit.AXES}
        return shuffle_audit.run(a.results_root, cohorts, a.manifest, a.metadata, a.annotations, a.quality_manifest,
                                 a.output, n_replicates=a.replicates)
    if a.command == "heldout-homology":
        from .core.bundle import as_float, read_csv
        from .data.panels import heldout_homology, homology_sensitivity

        heldout = {s: r["sequence"] for s, r in json.loads(Path(a.heldout_sequences).read_text()).items()}
        annotations = json.loads(Path(a.selection_sites).read_text())["annotations"]
        accessions = sorted({r["accession"] for r in read_csv(a.roster) if r["panel"] == "Hyperparameter-selection set"})
        hits = heldout_homology(heldout, {acc: annotations[acc]["sequence"] for acc in accessions})
        scores: dict[str, dict[str, float]] = {}
        for row in read_csv(a.scores):
            scores.setdefault(row["method"], {})[row["slug"]] = as_float(row["enrich_z"])
        result = {"best_hits": hits, "sensitivity": homology_sensitivity(scores, {h["slug"] for h in hits if h["close_relative"]})}
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
        return 0
    raise ValueError(a.command)


# --------------------------------------------------------------------------- parser

def benchmark_metadata_default() -> Path:
    return Path(__file__).resolve().parents[2] / "data/metadata/benchmark_metadata.csv"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cgj", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    groups = p.add_subparsers(dest="group", required=True)
    P = Path

    def cmd(group, name, help_text):
        sub = group.add_parser(name, help=help_text, description=help_text)
        return sub

    # protein
    s = groups.add_parser("protein", help="run the contact-gated Jacobian on one protein")
    given = s.add_mutually_exclusive_group(required=True)
    given.add_argument("--sequence", help="one-letter sequence")
    given.add_argument("--sequence-file", type=P, help="single-record FASTA or plain-text sequence")
    s.add_argument("--structure", type=P, required=True, help="predicted or experimental structure (PDB/mmCIF)")
    s.add_argument("--chain", help="structure chain; default: the chain with most Cα atoms (first in the file on a tie)")
    s.add_argument("--output", type=P, required=True)
    s.add_argument("--alpha", type=float, default=5.0)
    s.add_argument("--n-sectors", type=int, default=5)
    s.add_argument("--threshold", type=float, default=1.5)
    s.add_argument("--device", default="cuda")
    s.set_defaults(func=cmd_protein)

    # data
    d = groups.add_parser("data", help="inputs, structures, annotations and panels").add_subparsers(dest="command", required=True)
    s = cmd(d, "verify-proteingym", "check ProteinGym substitution files against SHA-256 checksums")
    s.add_argument("--data-dir", type=P, required=True)
    s.add_argument("--checksums", type=P, default=P(__file__).resolve().parents[2] / "configs/proteingym_v1.3_DMS_substitutions_sha256.csv")
    s.add_argument("--output", type=P, required=True)
    s = cmd(d, "prepare", "per-assay wild-type sequence and alignment; writes proteingym_samples.csv")
    s.add_argument("--proteingym-root", type=P, required=True)
    s.add_argument("--msa-root", type=P)
    s.add_argument("--output", type=P, required=True)
    s.add_argument("--datasets", nargs="*")
    s = cmd(d, "metadata", "biological class and UniProt accession per assay")
    s.add_argument("--manifest", type=P, required=True)
    s.add_argument("--output", type=P, required=True)
    s.add_argument("--cache-dir", type=P, required=True)
    s.add_argument("--offline", action="store_true")
    s = cmd(d, "metasheet", "record which method bundles are complete per assay")
    s.add_argument("--manifest", type=P, required=True)
    s.add_argument("--results-root", type=P, required=True)
    s.add_argument("--metadata", type=P)
    s.add_argument("--methods", nargs="+", required=True)
    s.add_argument("--output", type=P, required=True)
    s = cmd(d, "fetch-structures", "download one experimental structure per assay")
    s.add_argument("--metadata", type=P, required=True)
    s.add_argument("--output", type=P, required=True)
    s.add_argument("--cache-dir", type=P, required=True)
    s = cmd(d, "fetch-listed-structures", "download the structures listed in the shipped quality manifest")
    s.add_argument("--manifest", type=P, default=P(__file__).resolve().parents[2] / "data/metadata/structure_quality_manifest.csv")
    s.add_argument("--proteingym-root", type=P, required=True)
    s.add_argument("--inputs-root", type=P, help="prepared inputs; default <proteingym-root>/prepared_inputs")
    s.add_argument("--output", type=P, help="default <proteingym-root>/structures/structure_quality_manifest.csv")
    s = cmd(d, "structure-quality", "choose the chain and apply the coverage and resolution filter")
    s.add_argument("--structure-manifest", type=P, required=True)
    s.add_argument("--inputs-root", type=P, required=True)
    s.add_argument("--output", type=P, required=True)
    s = cmd(d, "fetch-sites", "UniProt functional sites or phosphosites")
    s.add_argument("--metadata", type=P, required=True)
    s.add_argument("--kind", choices=("functional", "phospho"), default="functional")
    s.add_argument("--output", type=P, required=True)
    s = cmd(d, "fetch-interfaces", "PDBe protein-protein interface residues")
    s.add_argument("--functional-sites", type=P, required=True)
    s.add_argument("--output", type=P, required=True)
    s = cmd(d, "panel-inputs", "write panel sequences with identity position maps")
    s.add_argument("--sequences", type=P, required=True)
    s.add_argument("--inputs-root", type=P, required=True)
    s.add_argument("--metadata-out", type=P, required=True)
    s = cmd(d, "build-heldout", "re-create the held-out panel from UniProt")
    s.add_argument("--benchmark-metadata", type=P, required=True)
    s.add_argument("--allostery-sequences", type=P, required=True)
    s.add_argument("--output", type=P, required=True)
    s = cmd(d, "build-allostery", "re-create the allostery panel annotations from the curated residue list")
    s.add_argument("--curation", type=P, required=True)
    s.add_argument("--output", type=P, required=True)
    s = cmd(d, "skempi-cycles", "same-chain SKEMPI v2 double-mutant cycles")
    s.add_argument("--skempi-csv", type=P)
    s.add_argument("--output", type=P, required=True)
    s = cmd(d, "skempi-panel", "map SKEMPI cycles to PDBe sequences")
    s.add_argument("--cycles", type=P, required=True)
    s.add_argument("--sequences-out", type=P, required=True)
    s.add_argument("--mapped-out", type=P, required=True)
    for parser in d.choices.values():
        parser.set_defaults(func=cmd_data)

    # model
    m = groups.add_parser("model", help="model inference").add_subparsers(dest="command", required=True)
    for name, text in (("sca", "SCA and the alignment-column filter (writes the filtered sequence used by all methods)"),
                       ("esmc", "ESM-C categorical Jacobian"), ("openfold3", "OpenFold3 prediction and pair representation")):
        s = cmd(m, name, text)
        s.add_argument("--manifest", type=P, required=True)
        s.add_argument("--results-root", type=P, required=True)
        s.add_argument("--slugs", nargs="*")
        if name == "sca":
            s.add_argument("--workers", type=int, default=1)
        else:
            s.add_argument("--device", default="cuda")
        if name == "openfold3":
            s.add_argument("--runner-yaml", type=P, default=P(__file__).resolve().parents[2] / "configs/openfold3_runner.yml")
            s.add_argument("--checkpoint", type=P, help="OpenFold3 weights; required for proteins not yet predicted")
    s = cmd(m, "openfold3-msa-check", "report the alignment source recorded by an OpenFold3 run")
    s.add_argument("--run-dir", type=P, required=True)
    s = cmd(m, "esmfold2", "ESMFold2 contacts for every protein with an ESM-C bundle")
    s.add_argument("--results-root", type=P, required=True)
    s.add_argument("--slugs", nargs="*")
    s.add_argument("--max-length", type=int, default=2000)
    s.add_argument("--min-separation", type=int, default=4,
                   help="4 = OF3 rule, written as 'esmfold2' (reported); 1 keeps |i-j| <= 3, written as 'esmfold2_minsep1'")
    s.add_argument("--overwrite", action="store_true")
    s = cmd(m, "proteinmpnn", "ProteinMPNN synthetic alignment on the OpenFold3 backbone")
    s.add_argument("--results-root", type=P, required=True)
    s.add_argument("--weights", type=P, required=True, help="vanilla_model_weights/v_48_020.pt")
    s.add_argument("--slugs", nargs="*")
    s.add_argument("--slugs-file", type=P, help="one slug per line")
    s.add_argument("--device", default="cuda")
    for name, text in (("attention", "ESM-C attention comparator"), ("sae", "sparse-autoencoder comparator")):
        s = cmd(m, name, text)
        s.add_argument("--results-root", type=P, required=True)
        s.add_argument("--slugs", nargs="*")
        s.add_argument("--slugs-file", type=P, help="one slug per line; for the SAE, the training and scoring set")
        s.add_argument("--device", default="cuda")
        if name == "sae":
            s.add_argument("--output", type=P, required=True, help="directory for the trained SAE (sae.pt)")
    s = cmd(m, "sae-rules", "the three exploratory SAE feature-selection rules, applied to a trained sae.pt")
    s.add_argument("--results-root", type=P, required=True)
    s.add_argument("--sae", type=P, required=True, help="sae.pt written by 'model sae'")
    s.add_argument("--slugs", nargs="*")
    s.add_argument("--slugs-file", type=P, help="one slug per line")
    s.add_argument("--device", default="cuda")
    for parser in m.choices.values():
        parser.set_defaults(func=cmd_model)

    # bundles
    b = groups.add_parser("bundles", help="contact graphs, gates and comparator bundles").add_subparsers(dest="command", required=True)
    for name, text in (("contact-graph", "OF3 contact map and contacts-only sectors"),
                       ("esmc-readout", "rewrite esmc with the reported read-out"),
                       ("gate", "OF3-gated couplings"), ("esmfold2-gate", "ESMFold2-gated couplings"),
                       ("comparators", "conservation, MI, Potts and SCA couplings"),
                       ("proteinmpnn", "ProteinMPNN couplings"), ("louvain", "Louvain communities"),
                       ("experimental-graph", "deposited-structure contact graphs")):
        s = cmd(b, name, text)
        s.add_argument("--results-root", type=P, required=True)
        s.add_argument("--slugs", nargs="*")
        if name in ("gate", "esmfold2-gate"):
            s.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0, 2.0, 5.0, 10.0])
        if name == "esmfold2-gate":
            s.add_argument("--contacts", default="esmfold2", help="esmfold2 (reported) or esmfold2_minsep1")
            s.add_argument("--prefix", help="output method prefix; default esmc_esmfold2gated")
        if name == "esmc-readout":
            s.add_argument("--convention", choices=("jacobian", "retained_diagonal"), default="jacobian")
        if name == "gate":
            s.add_argument("--base", default="esmc")
            s.add_argument("--prefix")
            s.add_argument("--no-hard", action="store_true")
            s.add_argument("--shuffle-control", action="store_true")
            s.add_argument("--shuffle-seed", type=int, default=0)
            s.add_argument("--convention", choices=("jacobian", "standard", "single", "retained_diagonal"),
                           default="jacobian")
        if name == "experimental-graph":
            s.add_argument("--quality-manifest", type=P, required=True)
        s.set_defaults(func=cmd_bundles)

    # evaluate
    e = groups.add_parser("evaluate", help="evaluation axes").add_subparsers(dest="command", required=True)
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--results-root", type=P, required=True)
    paths.add_argument("--output", type=P, required=True)
    common = argparse.ArgumentParser(add_help=False, parents=[paths])
    common.add_argument("--methods", nargs="+", default=["esmc", "esmc_of3gated_a5"])
    common.add_argument("--n-sectors", type=int, default=5)
    common.add_argument("--threshold", type=float, default=1.5)
    sites = argparse.ArgumentParser(add_help=False)
    sites.add_argument("--annotations", type=P, required=True)
    sites.add_argument("--metadata", type=P, required=True)
    s = e.add_parser("functional-sites", parents=[common, sites], help="curated-site enrichment")
    s.add_argument("--n-random", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--site-type")
    s = e.add_parser("dms", parents=[common], help="DMS enrichment")
    s.add_argument("--metasheet", type=P, required=True)
    s.add_argument("--sensitivity", choices=SENSITIVITY_CHOICES, default="mean_abs_effect")
    for name in ("structure", "coevolution"):
        s = e.add_parser(name, parents=[common], help=f"{name} axis")
        s.add_argument("--quality-manifest", type=P, required=True)
        s.add_argument("--metasheet", type=P, required=True)
        s.add_argument("--extra-methods", nargs="*", default=[])
    for name in ("contiguity", "conduit", "burial"):
        s = e.add_parser(name, parents=[common if name != "burial" else paths, sites], help=f"{name} on a contact graph")
        s.add_argument("--graph", choices=("of3", "esmfold2", "esmfold2_minsep1", "experimental"), required=True)
        if name == "conduit":
            s.add_argument("--n-random", type=int, default=2000)
            s.add_argument("--seed", type=int, default=0)
    s = e.add_parser("epistasis", parents=[common], help="matched DMS epistasis test")
    s.add_argument("--manifest", type=P, required=True)
    s.add_argument("--metadata", type=P)
    s = e.add_parser("skempi", parents=[common], help="SKEMPI interaction energies")
    s.add_argument("--cycles", type=P, required=True)
    s = e.add_parser("tsuboyama-census", help="testable residue pairs in Tsuboyama et al. 2023")
    s.add_argument("--csv", type=P, required=True)
    s.add_argument("--output", type=P, required=True)
    s = e.add_parser("contact-accuracy", help="OF3 and ESMFold2 contact F1 against experimental structures")
    s.add_argument("--results-root", type=P, required=True)
    s.add_argument("--quality-manifest", type=P, required=True)
    s.add_argument("--output", type=P, required=True)
    s.add_argument("--subset-scores", type=P, help="per-protein scores defining the gate-score subset "
                   "(the geometry comparison's functional_site_per_sample.csv)")
    for parser in e.choices.values():
        parser.set_defaults(func=cmd_evaluate)

    # benchmark
    k = groups.add_parser("benchmark", help="reported comparisons").add_subparsers(dest="command", required=True)
    cmd(k, "list", "list the reported comparisons")
    s = cmd(k, "run", "score the reported comparisons")
    s.add_argument("--proteingym-root", type=P, required=True)
    s.add_argument("--metadata", type=P, default=benchmark_metadata_default(),
                   help="benchmark classes and accessions (default: data/metadata/benchmark_metadata.csv)")
    s.add_argument("--quality-manifest", type=P, help="default: <proteingym-root>/structures/structure_quality_manifest.csv")
    s.add_argument("--output", type=P, required=True)
    s.add_argument("--labels", nargs="*")
    s = cmd(k, "summarize", "method means, paired tests and bootstrap intervals")
    s.add_argument("--output", type=P, required=True)
    s.add_argument("--metadata", type=P, default=benchmark_metadata_default(),
                   help="assay metadata with biological_class, uniprot_accession, dedup_group_id")
    s.add_argument("--labels", nargs="*")
    for parser in k.choices.values():
        parser.set_defaults(func=cmd_benchmark)

    # analysis
    n = groups.add_parser("analysis", help="sensitivity analyses").add_subparsers(dest="command", required=True)
    s = cmd(n, "shuffle-audit", "100 shuffled-contact realizations per assay")
    for flag in ("results-root", "manifest", "metadata", "annotations", "quality-manifest", "output"):
        s.add_argument(f"--{flag}", type=P, required=True)
    s.add_argument("--cohorts", type=P, required=True, help='JSON {"curated": [...], "dms": [...], "structure": [...]}')
    s.add_argument("--replicates", type=int, default=100)
    s = cmd(n, "esmfold2-contact-rule", "score both ESMFold2 contact rules on the paper's geometry cohorts")
    for flag in ("results-root", "annotations", "metadata", "masked-scores", "cohort-manifest", "output"):
        s.add_argument(f"--{flag}", type=P, required=True)
    s.add_argument("--n-boot", type=int, default=10000)
    s.add_argument("--seed", type=int, default=0)
    s = cmd(n, "heldout-homology", "sequence overlap of the held-out panel with the selection set")
    for flag in ("heldout-sequences", "selection-sites", "roster", "scores", "output"):
        s.add_argument(f"--{flag}", type=P, required=True)
    for parser in n.choices.values():
        parser.set_defaults(func=cmd_analysis)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())

"""The independent panels: held-out proteins, the allostery panel and SKEMPI double-mutant cycles.

The built panel files are in ``data/panels/``; the builders here re-create them
from UniProt, PDBe and SKEMPI v2 (current database releases may differ).

* Held-out panel: 24 proteins with no UniProt accession shared with the
  hyperparameter-selection set or the allostery panel; a polyprotein or an
  over-length entry is trimmed to the matching UniProt Chain/Domain window.
* Allostery panel: ten chains from the curated residue list
  ``data/panels/allostery_panel_curation.json``; positions are converted to the
  folded sequence and each residue identity is checked against UniProt.
* SKEMPI: same-chain double-mutant cycles, ``ΔΔG_int = ΔΔG_AB - ΔΔG_A - ΔΔG_B``
  with ``ΔΔG = RT ln(K_d,mut / K_d,wt)``, mapped to PDBe SEQRES positions.

Panel proteins are analysed without the alignment-column filter:
:func:`panel_inputs` writes each sequence with an identity position map.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from .annotations import FUNCTIONAL_TYPES

# --------------------------------------------------------------------------- inputs


def panel_inputs(sequences_json: Path, inputs_root: Path, metadata_out: Path) -> Path:
    """Per-protein ``<slug>_sequence.txt``, ``<slug>_filtered_sequence.txt`` and an identity position map.

    Also writes ``<inputs_root>/panel_samples.csv``, the manifest that
    ``cgj model esmc`` and ``cgj model openfold3`` take as ``--manifest``.
    """
    rows, manifest = [], []
    for slug, record in json.loads(Path(sequences_json).read_text()).items():
        sequence = record["sequence"].strip()
        directory = Path(inputs_root) / slug
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{slug}_sequence.txt").write_text(sequence)
        (directory / f"{slug}_filtered_sequence.txt").write_text(sequence)
        (directory / f"{slug}_filtered_position_map.json").write_text(json.dumps(
            {"indices": list(range(len(sequence))), "canonical_length": len(sequence),
             "method_length": len(sequence), "gap_threshold": 1.0, "coverage": 1.0}, indent=2))
        rows.append({"slug": slug, "uniprot_accession": record["uniprot_acc"], "name": record.get("name", ""),
                     "length": len(sequence), "biological_class": record.get("biological_class", "")})
        manifest.append({"slug": slug, "dataset_id": slug, "status": "ready",
                         "sequence_file": str(directory / f"{slug}_sequence.txt"), "data_dir": str(directory)})
    Path(metadata_out).parent.mkdir(parents=True, exist_ok=True)
    with Path(metadata_out).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (Path(inputs_root) / "panel_samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0].keys()))
        writer.writeheader()
        writer.writerows(manifest)
    return Path(metadata_out)


# --------------------------------------------------------------------------- held-out panel

HELDOUT_CANDIDATES = [
    ("ood_ca2", "P00918", "Carbonic anhydrase 2", "enzyme", None),
    ("ood_lyz", "P00698", "Lysozyme C (chicken)", "enzyme", None),
    ("ood_tryp", "P00760", "Cationic trypsin (bovine)", "enzyme", None),
    ("ood_gapdh", "P04406", "GAPDH", "enzyme", None),
    ("ood_pgk1", "P00558", "Phosphoglycerate kinase 1", "enzyme", None),
    ("ood_ppia", "P62937", "Peptidyl-prolyl isomerase A (CypA)", "enzyme", None),
    ("ood_cdk2", "P24941", "Cyclin-dependent kinase 2", "kinase", None),
    ("ood_pka", "P17612", "PKA catalytic subunit alpha", "kinase", None),
    ("ood_abl1", "P00519", "Tyrosine-protein kinase ABL1", "kinase", [r"protein kinase"]),
    ("ood_akt1", "P31749", "RAC-alpha S/T kinase (AKT1)", "kinase", None),
    ("ood_cdk1", "P06493", "Cyclin-dependent kinase 1", "kinase", None),
    ("ood_glut1", "P11166", "Glucose transporter 1 (SLC2A1)", "transporter", None),
    ("ood_aqp1", "P29972", "Aquaporin-1", "transporter", None),
    ("ood_romk", "P48048", "Inward-rectifier K+ channel (ROMK)", "transporter", None),
    ("ood_esr1", "P03372", "Estrogen receptor alpha", "transcription", None),
    ("ood_ar", "P10275", "Androgen receptor", "transcription", None),
    ("ood_tbp", "P20226", "TATA-box binding protein", "transcription", None),
    ("ood_fos", "P01100", "Proto-oncogene c-Fos", "transcription", None),
    ("ood_jun", "P05412", "Transcription factor Jun", "transcription", None),
    ("ood_groel", "P0A6F5", "GroEL (60 kDa chaperonin)", "chaperone", None),
    ("ood_hsp60", "P10809", "60 kDa heat shock protein (HSPD1)", "chaperone", None),
    ("ood_hsc70", "P11142", "Heat shock cognate 71 kDa (HSPA8)", "chaperone", None),
    ("ood_hsp90", "P07900", "HSP90-alpha (HSP90AA1)", "chaperone", None),
    ("ood_neur", "P03468", "Influenza neuraminidase (N2)", "viral", None),
    ("ood_hivrt", "P04585", "HIV-1 reverse transcriptase", "viral", [r"reverse transcriptase"]),
    # The identifier predates the identification of P03311 as the foot-and-mouth disease virus polyprotein.
    ("ood_polio3c", "P03311", "Foot-and-mouth disease virus 3C protease", "viral",
     [r"protease 3c", r"picornain 3c", r"\bprotein 3c\b"]),
]


def _uniprot_entry(accession: str, retries: int = 3) -> dict:
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{accession}.json", timeout=30) as r:
                record = json.load(r)
            break
        except Exception as exc:  # noqa: BLE001 - retried, then raised
            last = exc
            time.sleep(0.5 * (attempt + 1))
    else:
        raise RuntimeError(f"UniProt fetch failed for {accession}: {last}")
    sites, windows = [], []
    for feature in record.get("features", []):
        location = feature.get("location", {})
        start, end = (location.get("start") or {}).get("value"), (location.get("end") or {}).get("value")
        if start is None or end is None:
            continue
        if feature.get("type") in FUNCTIONAL_TYPES:
            sites.append({"type": feature["type"], "start": int(start), "end": int(end)})
        if feature.get("type") in {"Chain", "Domain"}:
            windows.append({"type": feature["type"], "desc": str(feature.get("description", "")),
                            "start": int(start), "end": int(end)})
    return {"sequence": (record.get("sequence") or {}).get("value", ""), "sites": sites, "windows": windows}


def _fold_window(entry: dict, patterns: list[str] | None, max_len: int) -> tuple[tuple[int, int] | None, str]:
    length = len(entry["sequence"])
    if patterns is None:
        return ((1, length), "full") if length <= max_len else (None, f"too_long_{length}")
    regexes = [re.compile(p, re.I) for p in patterns]
    options = []
    for window in entry["windows"]:
        if not any(r.search(window["desc"]) for r in regexes):
            continue
        s, e = window["start"], window["end"]
        if not 30 <= e - s + 1 <= max_len:
            continue
        n_sites = sum(1 for site in entry["sites"] if s <= site["start"] <= e or s <= site["end"] <= e)
        options.append((n_sites, e - s + 1, s, e, window["desc"]))
    if not options:
        return None, "no_matching_window"
    options.sort(key=lambda o: (o[0], o[1]), reverse=True)
    n_sites, _, s, e, desc = options[0]
    return ((s, e), f"window:{desc[:40]}") if n_sites else (None, "window_without_sites")


def build_heldout(out_dir: Path, excluded_accessions: set[str], max_len: int = 1100) -> dict:
    """Write ``heldout_sequences.json``, ``heldout_functional_sites.json`` and ``heldout_build_report.csv``."""
    sequences, annotations, report = {}, {}, []
    for slug, accession, name, klass, patterns in HELDOUT_CANDIDATES:
        row = {"slug": slug, "accession": accession, "name": name, "class": klass, "status": "dropped"}
        if accession in excluded_accessions:
            report.append({**row, "reason": "accession_overlap"})
            continue
        entry = _uniprot_entry(accession)
        full = entry["sequence"]
        if not full or not entry["sites"]:
            report.append({**row, "reason": "no_sequence_or_sites"})
            continue
        window, how = _fold_window(entry, patterns, max_len)
        if window is None:
            report.append({**row, "reason": how})
            continue
        s, e = window
        folded = full[s - 1:e]
        n_in = sum(1 for site in entry["sites"] if s <= site["start"] <= e or s <= site["end"] <= e)
        if full.count(folded) != 1 or n_in < 1:
            report.append({**row, "reason": "window_not_unique_or_without_sites"})
            continue
        sequences[slug] = {"uniprot_acc": accession, "name": name, "sequence": folded,
                           "fold_range": None if (s == 1 and e == len(full)) else [s, e],
                           "length": len(folded), "biological_class": klass}
        annotations[accession] = {"sequence": full, "sites": entry["sites"]}
        report.append({**row, "status": "kept", "reason": how, "fold_start": s, "fold_end": e,
                       "n_sites_in_window": n_in})
        time.sleep(0.2)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "heldout_sequences.json").write_text(json.dumps(sequences, indent=2) + "\n")
    (out_dir / "heldout_functional_sites.json").write_text(json.dumps(
        {"_meta": {"site_types": sorted(FUNCTIONAL_TYPES), "panel": "heldout"},
         "slug_to_accession": {s: r["uniprot_acc"] for s, r in sequences.items()},
         "annotations": annotations}, indent=1) + "\n")
    with (out_dir / "heldout_build_report.csv").open("w", newline="") as handle:
        fields = list(dict.fromkeys(k for r in report for k in r))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report)
    return {"n_kept": len(sequences), "n_candidates": len(HELDOUT_CANDIDATES)}


def heldout_homology(heldout_sequences: dict[str, str], selection_sequences: dict[str, str],
                     min_identity: float = 0.35, min_coverage: float = 0.80) -> list[dict]:
    """Best local hit (BLOSUM62, gap -11/-1) of each held-out sequence in the selection set."""
    from Bio import Align
    from Bio.Align import substitution_matrices

    aligner = Align.PairwiseAligner(mode="local", substitution_matrix=substitution_matrices.load("BLOSUM62"),
                                    open_gap_score=-11, extend_gap_score=-1)
    rows = []
    for slug, query in heldout_sequences.items():
        best = None
        for accession, target in selection_sequences.items():
            counts = aligner.align(query, target)[0].counts()
            aligned = counts.identities + counts.mismatches
            if aligned < 50:
                continue
            identity = counts.identities / (aligned + counts.gaps)
            coverage = aligned / len(query)
            key = identity * min(coverage / 0.5, 1.0)
            if best is None or key > best["_key"]:
                best = {"_key": key, "accession": accession, "identity": identity, "coverage": coverage,
                        "aligned": aligned}
        best = best or {"_key": 0.0, "accession": None, "identity": 0.0, "coverage": 0.0, "aligned": 0}
        best.pop("_key")
        best["close_relative"] = best["identity"] >= min_identity and best["coverage"] >= min_coverage
        rows.append({"slug": slug, "length": len(query), **best})
    return sorted(rows, key=lambda r: -r["identity"])


def homology_sensitivity(scores: dict[str, dict[str, float]], close: set[str], n_boot: int = 10000,
                         seed: int = 0) -> dict:
    """Paired gated-vs-ungated and gated-vs-contacts comparisons with and without close relatives."""
    from scipy.stats import wilcoxon

    units = sorted(scores["esmc_of3gated_a5"])
    gated = np.array([scores["esmc_of3gated_a5"][u] for u in units])
    out = {}
    for label, mask in (("all", np.ones(len(units), bool)),
                        ("excluding_close_relatives", np.array([u not in close for u in units]))):
        rng = np.random.default_rng(seed)
        out[label] = {}
        for name, reference in (("vs_ungated", "esmc"), ("vs_contacts", "oracle_of3pred_adj")):
            ref = np.array([scores[reference][u] for u in units])[mask]
            diff = gated[mask] - ref
            boot = diff[rng.integers(0, diff.size, size=(n_boot, diff.size))].mean(axis=1)
            out[label][name] = {"n": int(diff.size), "mean_ref": float(ref.mean()),
                                "mean_gated": float(gated[mask].mean()), "mean_diff": float(diff.mean()),
                                "ci95_lo": float(np.percentile(boot, 2.5)), "ci95_hi": float(np.percentile(boot, 97.5)),
                                "wilcoxon_p": float(wilcoxon(diff).pvalue)}
    return out


# --------------------------------------------------------------------------- allostery panel

ALLOSTERY_CHAINS = {
    "P31016": ("allo_psd95_pdz3", "PSD-95 PDZ3 (rat DLG4)", [302, 402]),
    "P0ABQ4": ("allo_dhfr", "E. coli DHFR", None), "P03023": ("allo_laci", "E. coli LacI", None),
    "P69905": ("allo_hba", "Human hemoglobin alpha", None), "P68871": ("allo_hbb", "Human hemoglobin beta", None),
    "P0A786": ("allo_atcase_cat", "E. coli ATCase catalytic", None),
    "P0A7F3": ("allo_atcase_reg", "E. coli ATCase regulatory", None),
    "P35557": ("allo_gck", "Human glucokinase", None), "P0A6Y8": ("allo_dnak", "E. coli DnaK", None),
    "O15530": ("allo_pdk1", "Human PDK1", None),
}
THREE_LETTER = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
                "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
                "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
ACCESSION = re.compile(r"([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9])")


def _chain_accession(entry: dict, role: str) -> str | None:
    name, role = entry["name"].lower(), role.strip().lower()
    if "hemoglobin" in name:
        return "P69905" if role.startswith("alpha") else "P68871" if role.startswith("beta") else None
    if "transcarbamoylase" in name or "atcase" in name:
        return "P0A7F3" if role.startswith("regulatory") else "P0A786" if role.startswith("catalytic") else None
    match = ACCESSION.search(entry["uniprot_acc"])
    return match.group(1) if match else None


def _own_residue(role: str, resnum: int) -> str | None:
    for code, number in re.findall(r"\b([A-Z][a-z]{2})\s?(\d+)", role):
        if code in THREE_LETTER and int(number) == resnum:
            return THREE_LETTER[code]
    match = re.match(r"\s*([A-Z][a-z]{2})\b", role)
    return THREE_LETTER.get(match.group(1)) if match else None


def build_allostery(curation_json: Path, out_dir: Path) -> list[dict]:
    """``allostery_panel_annotations.json`` (folded-sequence positions) and ``allostery_panel_sequences.json``."""
    panel = json.loads(Path(curation_json).read_text())["panel"]
    residues: dict[str, list] = defaultdict(list)
    for entry in panel:
        for kind, key, confidence in (("Allosteric", "allosteric_residues", "allosteric_confidence"),
                                      ("Active site", "active_residues", "active_confidence")):
            for residue in entry.get(key, []):
                accession = _chain_accession(entry, residue.get("role", ""))
                scheme = residue.get("scheme", "uniprot")
                if accession not in ALLOSTERY_CHAINS or scheme not in ("uniprot", "mature_protein", "pdb_auth"):
                    continue
                position = int(residue["resnum"]) + (1 if scheme == "mature_protein" else 0)
                residues[accession].append({"type": kind, "uniprot_pos": position, "role": residue.get("role", ""),
                                            "expected": _own_residue(residue.get("role", ""), int(residue["resnum"])),
                                            "citation": residue.get("citation") or residue.get("source", ""),
                                            "confidence": entry.get(confidence, "")})
    annotations, sequences, report = {}, {}, []
    for accession, (slug, name, fold_range) in ALLOSTERY_CHAINS.items():
        if accession not in residues:
            continue
        with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{accession}.fasta", timeout=60) as r:
            full = "".join(line.strip() for line in r.read().decode().splitlines() if not line.startswith(">"))
        offset = fold_range[0] - 1 if fold_range else 0
        folded = full[offset:fold_range[1]] if fold_range else full
        sites, matches, mismatches = [], 0, 0
        for site in residues[accession]:
            position = site["uniprot_pos"]
            ok = full[position - 1] == site["expected"] if 1 <= position <= len(full) and site["expected"] else None
            matches, mismatches = matches + (ok is True), mismatches + (ok is False)
            local = position - offset
            if fold_range and not 1 <= local <= len(folded):
                continue
            sites.append({"type": site["type"], "start": local, "end": local, "role": site["role"],
                          "citation": site["citation"], "confidence": site["confidence"],
                          "uniprot_pos": position, "id_check": ok})
        annotations[accession] = {"sequence": folded, "name": name, "fold_range": fold_range,
                                  "uniprot_length": len(full), "sites": sites}
        sequences[slug] = {"uniprot_acc": accession, "name": name, "sequence": folded,
                           "fold_range": fold_range, "length": len(folded)}
        report.append({"accession": accession, "slug": slug, "fold_len": len(folded), "id_match": matches,
                       "id_mismatch": mismatches,
                       "allosteric": sum(s["type"] == "Allosteric" for s in sites),
                       "active": sum(s["type"] == "Active site" for s in sites)})
    out_dir = Path(out_dir)
    (out_dir / "allostery_panel_annotations.json").write_text(json.dumps(
        {"_meta": {"source": "allostery_panel_curation.json", "frame": "folded-sequence 1-based"},
         "annotations": annotations}, indent=2) + "\n")
    (out_dir / "allostery_panel_sequences.json").write_text(json.dumps(sequences, indent=2) + "\n")
    return report


# --------------------------------------------------------------------------- SKEMPI

SKEMPI_URL = "https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv"
GAS_CONSTANT = 1.987204258e-3  # kcal/mol/K
SKEMPI_MUTATION = re.compile(r"^([A-Za-z])([A-Z])(-?\d+[A-Za-z]?)([A-Z])$")
THREE_TO_ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
                "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
                "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O"}


def _temperature(text: str) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)", text or "")
    t = float(match.group(1)) if match else 298.15
    return t if t > 150 else 298.15


def skempi_cycles(skempi_csv: Path | None, out_json: Path) -> int:
    """Same-chain double-mutant cycles with both single mutants measured in the same complex."""
    if skempi_csv and Path(skempi_csv).exists():
        text = Path(skempi_csv).read_text()
    else:
        with urllib.request.urlopen(SKEMPI_URL, timeout=120) as r:
            text = r.read().decode("latin-1")
    singles, doubles = defaultdict(dict), defaultdict(list)
    for row in csv.DictReader(io.StringIO(text), delimiter=";"):
        pdb, cleaned = (row.get("#Pdb") or "").strip(), (row.get("Mutation(s)_cleaned") or "").strip()
        try:
            kd_mut, kd_wt = float(row.get("Affinity_mut_parsed") or ""), float(row.get("Affinity_wt_parsed") or "")
        except ValueError:
            continue
        if not pdb or not cleaned or kd_mut <= 0 or kd_wt <= 0:
            continue
        ddg = GAS_CONSTANT * _temperature(row.get("Temperature", "")) * math.log(kd_mut / kd_wt)
        mutations = [m for m in cleaned.split(",") if m]
        if len(mutations) == 1:
            singles[pdb][mutations[0]] = ddg
        elif len(mutations) == 2:
            doubles[pdb].append((mutations[0], mutations[1], ddg))
    cycles = []
    for pdb, pairs in doubles.items():
        for a, b, ddg_ab in pairs:
            if a not in singles[pdb] or b not in singles[pdb]:
                continue
            pa, pb = SKEMPI_MUTATION.match(a.strip()), SKEMPI_MUTATION.match(b.strip())
            if not pa or not pb or pa.group(2) != pb.group(2):
                continue
            cycles.append({"pdb": pdb, "chain": pa.group(2), "mut_a": a, "mut_b": b,
                           "wt_a": pa.group(1), "pos_a": pa.group(3), "wt_b": pb.group(1), "pos_b": pb.group(3),
                           "ddg_a": round(singles[pdb][a], 3), "ddg_b": round(singles[pdb][b], 3),
                           "ddg_ab": round(ddg_ab, 3), "ddgint": round(ddg_ab - singles[pdb][a] - singles[pdb][b], 3)})
    Path(out_json).write_text(json.dumps({"_meta": {"source": "SKEMPI v2", "same_chain_only": True},
                                          "cycles": cycles}, indent=2) + "\n")
    return len(cycles)


def _pdbe_chain(pdb: str, chain: str):
    url = f"https://www.ebi.ac.uk/pdbe/api/pdb/entry/residue_listing/{pdb.lower()}/chain/{chain}"
    try:
        with urllib.request.urlopen(url, timeout=45) as r:
            molecules = json.loads(r.read().decode()).get(pdb.lower(), {}).get("molecules", [])
    except (urllib.error.HTTPError, OSError, json.JSONDecodeError):
        return None, None
    residues = [res for m in molecules for ch in m.get("chains", [])
                if ch.get("chain_id") == chain or ch.get("auth_asym_id") == chain for res in ch.get("residues", [])]
    if not residues:
        return None, None
    residues.sort(key=lambda r: r.get("residue_number", 0))
    index = {}
    for i, res in enumerate(residues):
        number, code = res.get("author_residue_number"), (res.get("author_insertion_code") or "").strip()
        if number is not None:
            index[f"{number}{code}"] = i
            if not code:
                index.setdefault(str(number), i)
    return "".join(THREE_TO_ONE.get(r.get("residue_name", "").upper(), "X") for r in residues), index


def skempi_panel(cycles_json: Path, sequences_out: Path, mapped_out: Path, max_len: int = 750) -> int:
    """Map cycles onto PDBe SEQRES positions; keep chains up to ``max_len`` with matching wild types."""
    by_chain = defaultdict(list)
    for cycle in json.loads(Path(cycles_json).read_text())["cycles"]:
        by_chain[(cycle["pdb"], cycle["chain"])].append(cycle)
    sequences, mapped = {}, []
    for (pdb_full, chain), cycles in sorted(by_chain.items()):
        pdb = pdb_full.split("_")[0]
        sequence, index = _pdbe_chain(pdb, chain)
        time.sleep(0.1)
        if not sequence or len(sequence) > max_len:
            continue
        slug = f"skempi_{pdb}_{chain}".lower()
        kept = []
        for c in cycles:
            i, j = index.get(c["pos_a"].strip()), index.get(c["pos_b"].strip())
            if i is None or j is None or sequence[i] != c["wt_a"] or sequence[j] != c["wt_b"]:
                continue
            kept.append({"slug": slug, "pdb": pdb, "chain": chain, "i": i, "j": j, "ddgint": c["ddgint"],
                         "abs_ddgint": abs(c["ddgint"]), "mut_a": c["mut_a"], "mut_b": c["mut_b"]})
        if kept:
            sequences[slug] = {"uniprot_acc": slug, "name": f"SKEMPI {pdb} chain {chain}", "sequence": sequence,
                               "fold_range": None, "length": len(sequence)}
            mapped.extend(kept)
    Path(sequences_out).write_text(json.dumps(sequences, indent=2) + "\n")
    Path(mapped_out).write_text(json.dumps({"_meta": {"source": "SKEMPI cycles mapped to sequence indices"},
                                            "cycles": mapped}, indent=2) + "\n")
    return len(mapped)

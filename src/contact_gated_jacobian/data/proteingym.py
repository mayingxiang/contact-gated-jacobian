"""ProteinGym v1.3 inputs: release check, per-assay manifest, sample metadata and run metasheet.

* :func:`verify_release` checks every substitution CSV against the SHA-256 list in
  ``configs/proteingym_v1.3_DMS_substitutions_sha256.csv``.
* :func:`prepare` reconstructs each assay's wild-type sequence from its first
  single mutant and finds its ProteinGym alignment; one row per assay in
  ``proteingym_samples.csv``.
* :func:`sample_metadata` assigns a coarse biological class per assay from the
  dataset ID and its UniProt record (cached JSON responses). The class table used
  for the reported results is ``data/metadata/benchmark_metadata.csv``.
* :func:`metasheet` records which method bundles are complete for each assay; the
  scorers select assays from it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from ..core.bundle import read_csv, write_csv
from ..evaluation.dms import parse_mutant

MSA_EXTENSIONS = (".a2m", ".a3m", ".fa", ".fasta", ".sto", ".stockholm")


def slugify(dataset_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", dataset_id.lower()).strip("_") or "sample"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_release(data_dir: Path, manifest: Path, output_root: Path) -> int:
    """Per-file size and SHA-256 comparison; nonzero exit on any missing, extra or mismatched file."""
    from ..core.records import RunRecord

    record = RunRecord(output_root, "data verify-proteingym", dict(data_dir=data_dir, manifest=manifest))
    expected = {row["filename"]: row for row in read_csv(manifest)}
    present = {p.name: p for p in Path(data_dir).iterdir() if p.is_file() and not p.name.startswith(".")}
    rows = []
    for name in sorted(set(expected) | set(present)):
        want, path = expected.get(name), present.get(name)
        row = {"filename": name, "in_manifest": want is not None, "on_disk": path is not None,
               "expected_size": int(want["size_bytes"]) if want else None,
               "observed_size": path.stat().st_size if path else None,
               "expected_sha256": want["sha256"] if want else None,
               "observed_sha256": sha256(path) if path else None}
        row["match"] = bool(want and path and row["expected_size"] == row["observed_size"]
                            and row["expected_sha256"] == row["observed_sha256"])
        rows.append(row)
        record.log(split="verify", **row)
    write_csv(Path(output_root) / "per_file_sha256.csv", rows)
    bad = [r["filename"] for r in rows if not r["match"]]
    record.finish("complete" if not bad else "mismatch", n_files=len(rows), n_match=len(rows) - len(bad), not_matching=bad)
    return 0 if not bad else 1


def reference_sequence(dms_csv: Path) -> str:
    """Wild-type sequence: the first single mutant's ``mutated_sequence`` with the wild-type residue restored."""
    with Path(dms_csv).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if "mutant" not in (reader.fieldnames or []) or "mutated_sequence" not in (reader.fieldnames or []):
            return ""
        for row in reader:
            mutant, mutated = row.get("mutant", ""), row.get("mutated_sequence", "")
            if not mutant or not mutated or ":" in mutant:
                continue
            parsed = parse_mutant(mutant)
            if len(parsed) != 1:
                continue
            wt, position, _ = parsed[0]
            if not 0 <= position - 1 < len(mutated):
                continue
            sequence = list(mutated)
            sequence[position - 1] = wt
            return "".join(sequence)
    return ""


def _msa_key(path: Path) -> str:
    stem = path.stem
    for pattern in (r"_full.*$", r"_theta.*$", r"_\d{4}-\d{2}-\d{2}.*$", r"_\d{2}-\d{2}-\d{4}.*$", r"_b\d+(?:\.\d+)?$"):
        stem = re.sub(pattern, "", stem)
    return stem


def find_alignment(dataset_id: str, msa_root: Path) -> str:
    """Alignment file for an assay: exact stem match, else the longest dataset-ID prefix match."""
    exact, keys = {}, []
    for ext in MSA_EXTENSIONS:
        for p in Path(msa_root).glob(f"**/*{ext}"):
            exact.setdefault(p.stem, str(p))
            exact.setdefault(slugify(p.stem), str(p))
            keys.append((_msa_key(p), str(p)))
    keys.sort(key=lambda item: len(item[0]), reverse=True)
    for name in (dataset_id, slugify(dataset_id)):
        if name in exact:
            return exact[name]
    matches = [path for key, path in keys if dataset_id == key or dataset_id.startswith(f"{key}_")]
    return matches[0] if matches else ""


def prepare(proteingym_root: Path, output_root: Path, msa_root: Path | None = None,
            datasets: list[str] | None = None) -> Path:
    """Write ``<output_root>/<slug>/<slug>_sequence.txt`` and ``proteingym_samples.csv``."""
    proteingym_root, output_root = Path(proteingym_root), Path(output_root)
    dms_dir = proteingym_root / "DMS_ProteinGym_substitutions"
    msa_root = Path(msa_root) if msa_root else proteingym_root / "DMS_msa_files"
    for directory in (dms_dir, msa_root):
        if not directory.exists():
            raise FileNotFoundError(f"Required ProteinGym directory not found: {directory}")
    files = sorted(dms_dir.glob("*.csv"))
    if datasets:
        files = [p for p in files if {p.stem, slugify(p.stem)} & set(datasets)]
    rows = []
    for dms_csv in files:
        slug = slugify(dms_csv.stem)
        sequence = reference_sequence(dms_csv)
        alignment = find_alignment(dms_csv.stem, msa_root)
        status = "ready" if sequence and alignment else ("missing_sequence" if not sequence else "missing_msa")
        sequence_file = output_root / slug / f"{slug}_sequence.txt"
        if status == "ready":
            sequence_file.parent.mkdir(parents=True, exist_ok=True)
            if not sequence_file.exists():
                sequence_file.write_text(sequence + "\n")
        rows.append({"slug": slug, "dataset_id": dms_csv.stem, "status": status, "sequence_file": str(sequence_file),
                     "msa_file": alignment, "dms_csv": str(dms_csv.resolve()), "data_dir": str(output_root / slug)})
    manifest = output_root / "proteingym_samples.csv"
    write_csv(manifest, rows)
    return manifest


# --------------------------------------------------------------------------- classes

TAXON_GROUPS = {"HUMAN": "human", "MOUSE": "mammal", "RAT": "mammal", "CHICK": "vertebrate", "YEAST": "fungi",
                "ARATH": "plant", "ECOLI": "bacteria", "BACSU": "bacteria", "PSEAI": "bacteria", "PSEAE": "bacteria",
                "KLEPN": "bacteria", "LAMBD": "virus", "SARS2": "virus", "ZIKV": "virus", "9HIV1": "virus",
                "HV1BR": "virus", "HV1B9": "virus", "HCVJF": "virus", "I34A1": "virus", "9INFA": "virus"}
VIRAL_CODES = {"9HIV1", "HV1BR", "HV1B9", "SARS2", "ZIKV", "HCVJF", "I34A1", "9INFA", "BPP22", "BPT7", "BP434", "AAV2S"}
GROUP_RULES = (
    ("kinase_signaling", ("src", "raf1", "mk01", "ephb2", "erbb2", "met", "pkn1", "tnks2", "tpk1")),
    ("transporter_channel", ("s22a1", "sc6a4", "vkor1", "kcne1", "kcnj2", "kcnh2", "scn5a", "npc1", "tpor", "ccr5",
                             "lyam1", "glpa")),
    ("transcription_dna_binding", ("p53", "brca1", "brca2", "gal4", "mafg", "nkx31", "pitx2", "yap1", "sox30", "tadbp",
                                   "ilf3", "aicda")),
    ("enzyme", ("blat", "dyr", "cp2c9", "tpmt", "nud15", "hmdh", "casp3", "casp7", "esta", "amie", "mthr", "otc",
                "cbpa2", "oxda", "mlac", "lgk", "kka2")),
    ("chaperone_proteostasis", ("hsp82", "dnja1", "prkn", "ube4b", "ubr5", "ubc9", "sumo1", "sqstm", "rd23a")),
    ("viral_protein", ("spike", "env", "r1ab", "rdrp", "polg", "tat", "rev", "pa", "ncap", "capsd")),
    ("scaffold_adaptor", ("grb2", "dlg4", "shoc2", "dock1", "src", "car11", "pabp", "rpc1", "rl40a")),
)
KEYWORD_RULES = (
    ("kinase_signaling", ("kinase", "phosphoprotein", "protein kinase", "signal transduction")),
    ("transporter_channel", ("transporter", "transport", "channel", "ion channel", "transmembrane", "receptor")),
    ("transcription_dna_binding", ("transcription", "dna-binding", "dna binding", "zinc-finger", "chromatin")),
    ("chaperone_proteostasis", ("chaperone", "ubiquitin", "proteasome", "sumoylation", "protein folding")),
    ("enzyme", ("enzyme", "hydrolase", "transferase", "oxidoreductase", "lyase", "isomerase", "ligase", "ec=")),
)
UNIPROT_FIELDS = "accession,id,protein_name,gene_names,organism_name,keyword,go,ec,xref_pdb,xref_pfam,xref_interpro"


def uniprot_entry(entry_name: str, cache_dir: Path, use_network: bool = True, timeout: float = 15.0) -> dict | None:
    """UniProtKB record for an entry name (e.g. ``P53_HUMAN``), cached as JSON."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (re.sub(r"[^A-Za-z0-9_.-]+", "_", entry_name) + ".json")
    if path.exists():
        record = json.loads(path.read_text())
        return None if record.get("not_found") else record
    if not use_network:
        return None
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(
        {"query": f"id:{entry_name}", "format": "json", "fields": UNIPROT_FIELDS, "size": "1"})
    request = urllib.request.Request(url, headers={"User-Agent": "contact-gated-jacobian"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            results = json.loads(response.read().decode("utf-8")).get("results") or []
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    if not results:
        path.write_text(json.dumps({"query_id": entry_name, "not_found": True}) + "\n")
        return None
    path.write_text(json.dumps(results[0], indent=2, sort_keys=True) + "\n")
    time.sleep(0.1)
    return results[0]


def _record_text(record: dict | None) -> str:
    if not record:
        return ""
    description = record.get("proteinDescription") or {}
    name = ((description.get("recommendedName") or {}).get("fullName") or {}).get("value") or next(
        ((s.get("fullName") or {}).get("value") for s in description.get("submissionNames") or []
         if (s.get("fullName") or {}).get("value")), "")
    chunks = [str(record.get("uniProtkbId") or ""), str(name),
              ";".join((g.get("geneName") or {}).get("value", "") for g in record.get("genes") or []
                       if (g.get("geneName") or {}).get("value")),
              str((record.get("organism") or {}).get("scientificName") or "")]
    chunks += [str(k.get("name") or k.get("id") or "") for k in record.get("keywords") or []]
    chunks += [json.dumps(c, sort_keys=True) for c in record.get("comments") or []]
    for xref in record.get("uniProtKBCrossReferences") or []:
        chunks += [str(xref.get("database") or ""), str(xref.get("id") or "")]
        chunks += [str(p.get("value") or "") for p in xref.get("properties") or []]
    chunks += ["EC=" + str(ec.get("value") or "")
               for ec in description.get("recommendedName", {}).get("ecNumbers", []) or []]
    return " ".join(chunks).lower()


def classify(dataset_id: str, record: dict | None) -> tuple[str, str]:
    """(biological class, rule source) from organism code, protein-name rules, then UniProt text."""
    parts = dataset_id.split("_")
    group, organism = (parts[0].lower() if parts else ""), (parts[1] if len(parts) > 1 else "")
    if TAXON_GROUPS.get(organism) == "virus" or organism.startswith("9") or organism in VIRAL_CODES:
        return "viral_protein", "organism_code"
    for name, groups in GROUP_RULES:
        if group in groups:
            return name, "dataset_id_rules"
    text = _record_text(record)
    if text:
        if "ec=" in text:
            return "enzyme", "uniprot_ec"
        for name, tokens in KEYWORD_RULES:
            if any(t in text for t in tokens):
                return name, "uniprot_keywords"
    lowered = dataset_id.lower()
    if "binding" in lowered:
        return "binding_interaction", "dataset_id_assay"
    if "activity" in lowered or "function" in lowered:
        return "enzyme_or_functional", "dataset_id_assay"
    return "other", "fallback"


def sample_metadata(manifest: Path, output_csv: Path, cache_dir: Path, use_network: bool = True) -> Path:
    rows = []
    for row in read_csv(manifest):
        dataset_id = row["dataset_id"]
        parts = dataset_id.split("_")
        entry = "_".join(parts[:2]) if len(parts) >= 2 else dataset_id
        record = uniprot_entry(entry, cache_dir, use_network)
        klass, source = classify(dataset_id, record)
        rows.append({"slug": row["slug"], "dataset_id": dataset_id, "sample_class": klass, "biological_class": klass,
                     "class_source": source, "uniprot_query_id": entry,
                     "uniprot_accession": (record or {}).get("primaryAccession", "")})
    write_csv(output_csv, rows)
    return Path(output_csv)


def metasheet(manifest: Path, results_root: Path, output_csv: Path, methods: list[str],
              metadata_csv: Path | None = None) -> Path:
    """One row per assay with ``manifest_status`` and ``<method>_status`` (complete / partial / missing)."""
    metadata = {r["slug"]: r for r in read_csv(metadata_csv)} if metadata_csv else {}
    rows = []
    for row in read_csv(manifest):
        slug = row["slug"]
        meta = metadata.get(slug, {})
        out = {"slug": slug, "dataset_id": row["dataset_id"],
               "sample_class": meta.get("biological_class") or meta.get("sample_class") or "unclassified",
               "manifest_status": row["status"], "sequence_file": row.get("sequence_file", ""),
               "msa_file": row.get("msa_file", ""), "dms_csv": row.get("dms_csv", "")}
        for column in ("biological_class", "uniprot_accession"):
            if column in meta:
                out[column] = meta[column]
        for method in methods:
            directory = Path(results_root) / slug / method
            data, info = directory / f"{method}_data.npy", directory / "results.json"
            out[f"{method}_status"] = ("complete" if data.exists() and info.exists()
                                       else "partial" if directory.exists() else "missing")
        rows.append(out)
    write_csv(output_csv, rows)
    return Path(output_csv)


def read_manifest(path: Path) -> list[dict[str, Any]]:
    return read_csv(path)

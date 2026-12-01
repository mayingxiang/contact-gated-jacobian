"""Experimental structures for the structural-continuity axis and contact accuracy.

Selection per assay: (1) a PDB ID in the dataset name; (2) the UniProt PDB
cross-reference ranked X-ray first, then by resolution, then by ID; (3) an
AlphaFold DB model (never used by the reported structural analyses, which keep
``pdb_from_dataset_id`` and ``uniprot_pdb`` only).

Quality filter: the chain named in the cross-reference, otherwise the largest
chain no longer than 1.25 x the assay sequence; usable when it has at least 30 Cα
residues, covers 50-125 % of the assay sequence and the resolution is at most 4 Å.

UniProt cross-references change over time; the structures used for the reported
results are listed in ``data/metadata/structure_quality_manifest.csv``.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from ..core.bundle import read_csv, write_csv
from ..core.structure import _tokenize_cif_line, read_sequence_file

AFDB_VERSIONS = (4, 3, 2, 1)
MIN_COVERAGE, MAX_COVERAGE, MIN_RESIDUES, MAX_RESOLUTION = 0.5, 1.25, 30, 4.0
USER_AGENT = {"User-Agent": "contact-gated-jacobian"}


def pdb_id_from_dataset(dataset_id: str) -> str:
    for token in reversed(re.split(r"[_-]+", dataset_id)):
        token = token.strip()
        if re.fullmatch(r"\d{4}", token):
            continue
        if re.fullmatch(r"[0-9][A-Za-z0-9]{3}", token):
            return token.upper()
    return ""


def _download(url: str, dest: Path, timeout: float) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=timeout) as response:
            data = response.read()
    except urllib.error.HTTPError as exc:
        return False, f"http_{exc.code}"
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        return False, type(exc).__name__
    if len(data) < 1000:
        return False, "download_too_small"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True, "downloaded"


def uniprot_pdb_record(query_id: str, accession: str, cache_dir: Path, timeout: float = 30.0) -> dict | None:
    key = accession or query_id
    if not key:
        return None
    path = Path(cache_dir) / (re.sub(r"[^A-Za-z0-9_.-]+", "_", key) + ".json")
    if path.exists():
        record = json.loads(path.read_text())
        return None if record.get("not_found") else record
    query = f"accession:{accession}" if accession else f"id:{query_id}"
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(
        {"query": query, "format": "json", "fields": "accession,id,protein_name,gene_names,organism_name,xref_pdb",
         "size": "1"})
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=timeout) as response:
            results = json.loads(response.read().decode("utf-8")).get("results") or []
    except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results[0] if results else {"query": query, "not_found": True}, indent=2) + "\n")
    return results[0] if results else None


def _resolution(value: str) -> float:
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", value or "")
    return float(match.group(1)) if match else 999.0


def best_pdb_crossref(record: dict | None) -> dict[str, str] | None:
    refs = []
    for xref in (record or {}).get("uniProtKBCrossReferences") or []:
        if xref.get("database") != "PDB":
            continue
        props = {str(p.get("key") or ""): str(p.get("value") or "") for p in xref.get("properties") or []}
        refs.append({"pdb_id": str(xref.get("id") or "").upper(), "method": props.get("Method", ""),
                     "resolution": props.get("Resolution", ""), "chains": props.get("Chains", "")})
    if not refs:
        return None
    refs.sort(key=lambda r: (0 if "x-ray" in r["method"].lower() else 1, _resolution(r["resolution"]), r["pdb_id"]))
    return refs[0]


def fetch(metadata_csv: Path, structures_root: Path, cache_dir: Path, *, timeout: float = 30.0,
          alphafold: bool = False) -> Path:
    """Download one structure per assay; writes ``structure_manifest.csv``."""
    structures_root = Path(structures_root)
    rows = []
    for row in read_csv(metadata_csv):
        slug, dataset_id = row["slug"], row["dataset_id"]
        directory = structures_root / slug
        base = {"slug": slug, "dataset_id": dataset_id, "biological_class": row.get("biological_class", ""),
                "uniprot_accession": row.get("uniprot_accession", "")}
        entry = row.get("uniprot_query_id") or "_".join(dataset_id.split("_")[:2])
        record = uniprot_pdb_record(entry, row.get("uniprot_accession", ""), cache_dir, timeout)
        accession = row.get("uniprot_accession") or (record or {}).get("primaryAccession", "")
        candidates = []
        if pdb_id_from_dataset(dataset_id):
            candidates.append(("pdb_from_dataset_id", pdb_id_from_dataset(dataset_id), ""))
        ref = best_pdb_crossref(record)
        if ref:
            candidates.append(("uniprot_pdb", ref["pdb_id"],
                               f"method={ref['method']}; resolution={ref['resolution']}; chains={ref['chains']}"))
        result = {**base, "status": "missing", "structure_source": "missing", "structure_id": accession,
                  "structure_path": "", "notes": "no_structure_found"}
        for source, pdb_id, notes in candidates:
            dest = directory / f"{pdb_id}.cif"
            ok, how = (True, "existing") if dest.exists() else _download(
                f"https://files.rcsb.org/download/{pdb_id}.cif", dest, timeout)
            if ok:
                result = {**base, "status": "ok", "structure_source": source, "structure_id": pdb_id,
                          "structure_path": str(dest), "notes": f"{how}; {notes}" if notes else how}
                break
        if result["status"] != "ok" and alphafold and accession:
            for version in AFDB_VERSIONS:
                dest = directory / f"AF-{accession}-F1-model_v{version}.cif"
                ok, how = (True, "existing") if dest.exists() else _download(
                    f"https://alphafold.ebi.ac.uk/files/AF-{accession}-F1-model_v{version}.cif", dest, timeout)
                if ok:
                    result = {**base, "status": "ok", "structure_source": "alphafold", "structure_id": accession,
                              "structure_path": str(dest), "notes": how}
                    break
        rows.append(result)
        time.sleep(0.05)
    out = structures_root / "structure_manifest.csv"
    write_csv(out, rows)
    return out


def _note(notes: str, key: str) -> str:
    match = re.search(rf"{re.escape(key)}=([^;]+)", notes or "")
    return match.group(1).strip() if match else ""


def _chain_hints(notes: str) -> set[str]:
    hints = set()
    for part in _note(notes, "chains").split(","):
        for chain in part.split("=", 1)[0].strip().split("/"):
            if chain.strip() and chain.strip() not in {".", "?"}:
                hints.add(chain.strip())
    return hints


def chain_residue_counts(path: Path) -> dict[str, int]:
    """Number of distinct Cα residues per chain in model 1 of an mmCIF."""
    residues: dict[str, set] = {}
    in_loop, headers, atom_loop, idx = False, [], False, {}

    def column(names):
        return next((idx[n] for n in names if n in idx), None)

    with Path(path).open(errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                if atom_loop and headers:
                    break
                continue
            if line == "loop_":
                in_loop, headers, atom_loop, idx = True, [], False, {}
                continue
            if in_loop and line.startswith("_"):
                headers.append(line.split()[0])
                atom_loop = atom_loop or line.startswith("_atom_site.")
                continue
            if not atom_loop or not headers:
                if in_loop and not line.startswith("_"):
                    in_loop = False
                continue
            if not idx:
                idx = {name: i for i, name in enumerate(headers)}
            tokens = _tokenize_cif_line(line)
            if len(tokens) < len(headers):
                continue
            atom = column(("_atom_site.label_atom_id", "_atom_site.auth_atom_id"))
            chain = column(("_atom_site.auth_asym_id", "_atom_site.label_asym_id"))
            seq = column(("_atom_site.auth_seq_id", "_atom_site.label_seq_id"))
            comp = column(("_atom_site.auth_comp_id", "_atom_site.label_comp_id"))
            model = column(("_atom_site.pdbx_PDB_model_num",))
            if atom is None or chain is None or seq is None:
                continue
            if model is not None and tokens[model] not in ("1", ".", "?"):
                continue
            if tokens[atom].upper() != "CA" or tokens[chain] in ("", ".", "?") or tokens[seq] in ("", ".", "?"):
                continue
            residues.setdefault(tokens[chain], set()).add((tokens[seq], tokens[comp] if comp is not None else ""))
    return {c: len(r) for c, r in residues.items()}


def choose_chain(counts: dict[str, int], length: int, hints: set[str],
                 max_coverage: float = MAX_COVERAGE) -> tuple[str, int, str]:
    matched = {c: counts[c] for c in hints if c in counts}
    if matched:
        chain, n = max(matched.items(), key=lambda item: item[1])
        return chain, n, "metadata_chain"
    if length > 0:
        plausible = {c: n for c, n in counts.items() if n <= length * max_coverage}
        if plausible:
            chain, n = max(plausible.items(), key=lambda item: item[1])
            return chain, n, "largest_plausible_chain"
    chain, n = max(counts.items(), key=lambda item: item[1])
    return chain, n, "largest_chain"


def quality(structure_manifest: Path, inputs_root: Path, output_csv: Path, *, min_coverage: float = MIN_COVERAGE,
            max_coverage: float = MAX_COVERAGE, min_residues: int = MIN_RESIDUES,
            max_resolution: float = MAX_RESOLUTION) -> Path:
    """Add ``best_chain``, ``structure_coverage``, ``quality_status`` and ``sequence_path`` to every row."""
    rows = []
    for row in read_csv(structure_manifest):
        slug = row["slug"]
        sequence_path = Path(inputs_root) / slug / f"{slug}_sequence.txt"
        length = len(read_sequence_file(sequence_path)) if sequence_path.exists() else 0
        hints = _chain_hints(row.get("notes", ""))
        resolution_text = _note(row.get("notes", ""), "resolution")
        match = re.search(r"([0-9]+(?:\.[0-9]+)?)", resolution_text or "")
        resolution = float(match.group(1)) if match else None
        out: dict[str, Any] = {**row, "sequence_length": length, "sequence_path": str(sequence_path),
                               "experimental_method": _note(row.get("notes", ""), "method"),
                               "resolution": resolution_text, "candidate_chains": "/".join(sorted(hints)),
                               "best_chain": "", "best_chain_source": "", "best_chain_residues": 0,
                               "structure_coverage": 0.0, "quality_status": "unusable", "quality_reason": ""}
        reasons = []
        if row.get("status") != "ok":
            reasons.append("structure_fetch_not_ok")
        if length <= 0:
            reasons.append("missing_sequence")
        if not row.get("structure_path") or not Path(row["structure_path"]).exists():
            reasons.append("structure_file_not_found")
        counts = chain_residue_counts(Path(row["structure_path"])) if not reasons else {}
        if not counts and not reasons:
            reasons.append("no_ca_residues")
        if counts:
            chain, n, how = choose_chain(counts, length, hints, max_coverage)
            coverage = n / length if length > 0 else 0.0
            out.update(best_chain=chain, best_chain_source=how, best_chain_residues=n, structure_coverage=coverage)
            if n < min_residues:
                reasons.append(f"best_chain_residues<{min_residues}")
            if coverage < min_coverage:
                reasons.append(f"coverage<{min_coverage:.2f}")
            if coverage > max_coverage:
                reasons.append(f"coverage>{max_coverage:.2f}")
            if hints and how != "metadata_chain":
                reasons.append("metadata_chain_not_found")
        if resolution is not None and math.isfinite(resolution) and resolution > max_resolution:
            reasons.append(f"resolution>{max_resolution:.2f}")
        out["quality_status"] = "usable" if not reasons else "unusable"
        out["quality_reason"] = "passed" if not reasons else ";".join(reasons)
        rows.append(out)
    write_csv(output_csv, rows)
    return Path(output_csv)


def fetch_listed(manifest_csv: Path, structures_root: Path, inputs_root: Path, output_csv: Path, *,
                 timeout: float = 30.0) -> tuple[Path, int]:
    """Download the structures named in a shipped quality manifest; no reselection.

    Each PDB entry is saved as ``<structures_root>/<slug>/<ID>.cif`` and the rows are
    written to ``output_csv`` with local ``structure_path`` and ``sequence_path``
    (``<inputs_root>/<slug>/<slug>_sequence.txt``); chains, coverage and quality
    status are kept as listed. ``chain_residues_match`` compares the Cα residue count
    of the listed chain in the downloaded file with the listed count. Returns the
    output path and the number of usable rows that could not be downloaded or did not
    match.
    """
    rows, problems = [], 0
    for row in read_csv(manifest_csv):
        slug, pdb_id = row["slug"], (row.get("structure_id") or "").upper()
        out = {**row, "sequence_path": str(Path(inputs_root) / slug / f"{slug}_sequence.txt"),
               "download_status": "not_listed", "chain_residues_match": ""}
        if row.get("structure_source") in ("pdb_from_dataset_id", "uniprot_pdb") and pdb_id:
            dest = Path(structures_root) / slug / f"{pdb_id}.cif"
            ok, how = (True, "existing") if dest.exists() else _download(
                f"https://files.rcsb.org/download/{pdb_id}.cif", dest, timeout)
            out.update(structure_path=str(dest) if ok else "", download_status=how)
            if ok and row.get("best_chain") and str(row.get("best_chain_residues", "")).strip():
                found = chain_residue_counts(dest).get(row["best_chain"], 0)
                out["chain_residues_match"] = found == int(float(row["best_chain_residues"]))
            if row.get("quality_status") == "usable" and (not ok or out["chain_residues_match"] is False):
                problems += 1
            time.sleep(0.05)
        rows.append(out)
    write_csv(output_csv, rows)
    return Path(output_csv), problems

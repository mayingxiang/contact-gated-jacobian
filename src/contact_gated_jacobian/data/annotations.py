"""Site annotations from UniProt and PDBe.

The snapshots used for the reported results are in ``data/annotations/``
(UniProt REST API, May-June 2026); re-fetching gives the current database
release, which can differ.

All files share one format::

    {"_meta": {...}, "annotations": {accession: {"sequence": str,
        "sites": [{"type": str, "start": int, "end": int}, ...]}}}

with 1-based positions in the UniProt sequence.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..evaluation.functional_sites import slug_accessions

FUNCTIONAL_TYPES = {"Active site", "Binding site", "Site", "DNA binding", "Metal binding", "Calcium binding"}
PDBE_INTERFACE = "https://www.ebi.ac.uk/pdbe/graph-api/uniprot/interface_residues/{accession}"


def _uniprot(accession: str, timeout: int = 30) -> dict:
    with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{accession}.json", timeout=timeout) as r:
        return json.load(r)


def _span(feature: dict) -> tuple[int, int] | None:
    location = feature.get("location", {})
    start, end = (location.get("start") or {}).get("value"), (location.get("end") or {}).get("value")
    return (int(start), int(end)) if start is not None and end is not None else None


def uniprot_sites(metadata_csv: Path, output: Path, kind: str = "functional", sleep: float = 0.1) -> Path:
    """``kind="functional"``: active, binding, general, DNA-, metal- and calcium-binding sites.
    ``kind="phospho"``: modified residues described as phosphorylated."""
    slugs = slug_accessions(metadata_csv)
    annotations, errors = {}, 0
    for accession in sorted(set(slugs.values())):
        try:
            record = _uniprot(accession)
        except Exception:  # noqa: BLE001 - counted in _meta
            errors += 1
            continue
        sites = []
        for feature in record.get("features", []):
            span = _span(feature)
            if span is None:
                continue
            if kind == "functional" and feature.get("type") in FUNCTIONAL_TYPES:
                sites.append({"type": feature["type"], "start": span[0], "end": span[1]})
            elif kind == "phospho" and feature.get("type") == "Modified residue" \
                    and "Phospho" in (feature.get("description") or ""):
                sites.append({"type": "Phosphosite", "start": span[0], "end": span[1],
                              "desc": feature.get("description", "")})
        annotations[accession] = {"sequence": (record.get("sequence") or {}).get("value", ""), "sites": sites}
        time.sleep(sleep)
    meta = {"source": "UniProt REST", "kind": kind, "n_accessions": len(set(slugs.values())), "n_errors": errors}
    Path(output).write_text(json.dumps({"_meta": meta, "slug_to_accession": slugs,
                                        "annotations": annotations}, indent=1) + "\n")
    return Path(output)


def pdbe_interfaces(functional_sites: Path, output: Path, sleep: float = 0.1) -> Path:
    """Protein-protein interface residues (PDBe graph API, UniProt numbering)."""
    reference = json.loads(Path(functional_sites).read_text()).get("annotations", {})
    annotations = {}
    for accession in sorted(reference):
        try:
            with urllib.request.urlopen(PDBE_INTERFACE.format(accession=accession), timeout=45) as r:
                record = json.loads(r.read().decode()).get(accession)
        except (urllib.error.HTTPError, OSError, json.JSONDecodeError):
            record = None
        residues = set()
        for partner in (record or {}).get("data", []):
            for span in partner.get("residues", []):
                start, end = span.get("startIndex"), span.get("endIndex")
                if start is not None:
                    residues.update(range(int(start), int(end or start) + 1))
        if residues:
            annotations[accession] = {"sequence": reference[accession].get("sequence") or record.get("sequence", ""),
                                      "sites": [{"type": "Interface", "start": u, "end": u} for u in sorted(residues)]}
        time.sleep(sleep)
    Path(output).write_text(json.dumps({"_meta": {"source": "PDBe graph-api interface_residues", "type": "Interface"},
                                        "annotations": annotations}, indent=2) + "\n")
    return Path(output)

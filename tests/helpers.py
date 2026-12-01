"""Synthetic proteins for the tests (no model weights or downloads)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from contact_gated_jacobian.core.bundle import save_bundle
from contact_gated_jacobian.core.structure import contact_map

AMINO = "ACDEFGHIKLMNPQRSTVWY"


def helix_coordinates(length: int, seed: int = 0) -> np.ndarray:
    """A compact helical chain (rise 1.5 Å, radius 2.3 Å, 100° per residue) with small noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    angle = np.deg2rad(100.0) * t
    coords = np.stack([2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * t], axis=1)
    return coords + rng.normal(scale=0.2, size=coords.shape)


def write_pdb(path: Path, coords: np.ndarray, sequence: str, chain: str = "A") -> Path:
    three = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE",
             "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER",
             "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR"}
    lines = [f"ATOM  {i + 1:5d}  CA  {three[aa]} {chain}{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
             for i, (aa, (x, y, z)) in enumerate(zip(sequence, coords))]
    Path(path).write_text("\n".join(lines) + "\nEND\n")
    return Path(path)


def synthetic_protein(root: Path, slug: str = "toy", length: int = 60, seed: int = 0) -> dict:
    """ESM-C-like coupling, an OF3-like contact bundle and annotations for one protein."""
    rng = np.random.default_rng(seed)
    sequence = "".join(rng.choice(list(AMINO), size=length))
    coords = helix_coordinates(length, seed)
    contacts = contact_map(coords)
    coupling = np.abs(rng.normal(size=(length, length))).astype(np.float32)
    coupling = (coupling + coupling.T) / 2
    block = slice(10, 22)
    coupling[block, block] += 3.0
    pmap = np.arange(length)
    base = {"coupling": coupling, "eigenvectors": np.eye(length, 5, dtype=np.float32),
            "eigenvalues": np.ones(5, dtype=np.float32), "sequence": sequence,
            "canonical_sequence": sequence, "position_map": pmap}
    save_bundle(Path(root) / slug / "esmc", "esmc", base, {"method": "esmc"})
    oracle = {"matrix": contacts.astype(np.float32), "eigenvectors": np.eye(length, 5, dtype=np.float32),
              "sequence": sequence, "canonical_sequence": sequence, "position_map": pmap}
    save_bundle(Path(root) / slug / "oracle_of3pred_adj", "oracle_of3pred_adj", oracle, {"method": "oracle"})
    return {"slug": slug, "sequence": sequence, "coords": coords, "contacts": contacts}


def write_annotations(path: Path, accession: str, sequence: str, sites: list[tuple[str, int]]) -> Path:
    Path(path).write_text(json.dumps({"annotations": {accession: {
        "sequence": sequence, "sites": [{"type": t, "start": p, "end": p} for t, p in sites]}}}))
    return Path(path)

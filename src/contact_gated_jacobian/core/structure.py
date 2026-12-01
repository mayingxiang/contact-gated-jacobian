"""Structure parsing, Cα contact maps and sequence-to-structure mapping."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import numpy as np

CONTACT_THRESHOLD = 8.0  # Å, Cα-Cα, inclusive
MIN_SEPARATION = 4  # pairs with |i - j| <= 3 are removed

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y",
}


# --------------------------------------------------------------------------- contacts

def contact_map(ca_coords: np.ndarray, threshold: float = CONTACT_THRESHOLD) -> np.ndarray:
    """Binary contact map: Cα distance <= ``threshold`` and sequence separation > 3.

    Returns a symmetric ``int8`` matrix with a zero diagonal band ``|i - j| <= 3``.
    """
    n = len(ca_coords)
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    contacts = (dist <= threshold).astype(np.int8)
    for offset in range(MIN_SEPARATION):
        np.fill_diagonal(contacts[offset:, :n - offset], 0)
        np.fill_diagonal(contacts[:n - offset, offset:], 0)
    return contacts


def distance_map(ca_coords: np.ndarray) -> np.ndarray:
    """Pairwise Cα-Cα distances in Å."""
    diff = ca_coords[:, None, :] - ca_coords[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


# --------------------------------------------------------------------------- parsing

def _tokenize_cif_line(line: str) -> list[str]:
    lexer = shlex.shlex(line, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def _parse_cif_ca(path: Path, chain: str) -> tuple[np.ndarray, list[str], str]:
    coords: list[list[float]] = []
    residue_ids: list[str] = []
    residue_names: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    in_loop = False
    headers: list[str] = []
    atom_site_loop = False
    idx: dict[str, int] = {}

    def column(names: tuple[str, ...]) -> int | None:
        for name in names:
            if name in idx:
                return idx[name]
        return None

    with path.open(errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                if atom_site_loop and headers:
                    break
                continue
            if line == "loop_":
                in_loop, headers, atom_site_loop, idx = True, [], False, {}
                continue
            if in_loop and line.startswith("_"):
                headers.append(line.split()[0])
                if line.startswith("_atom_site."):
                    atom_site_loop = True
                continue
            if not atom_site_loop or not headers:
                if in_loop and not line.startswith("_"):
                    in_loop = False
                continue
            if not idx:
                idx = {name: i for i, name in enumerate(headers)}
            tokens = _tokenize_cif_line(line)
            if len(tokens) < len(headers):
                continue
            atom_i = column(("_atom_site.label_atom_id", "_atom_site.auth_atom_id"))
            chain_i = column(("_atom_site.auth_asym_id", "_atom_site.label_asym_id"))
            seq_i = column(("_atom_site.auth_seq_id", "_atom_site.label_seq_id"))
            comp_i = column(("_atom_site.auth_comp_id", "_atom_site.label_comp_id"))
            x_i = column(("_atom_site.Cartn_x",))
            y_i = column(("_atom_site.Cartn_y",))
            z_i = column(("_atom_site.Cartn_z",))
            model_i = column(("_atom_site.pdbx_PDB_model_num",))
            if any(i is None for i in (atom_i, chain_i, seq_i, comp_i, x_i, y_i, z_i)):
                continue
            if model_i is not None and tokens[model_i] not in ("1", ".", "?"):
                continue
            if tokens[atom_i].upper() != "CA" or tokens[chain_i] != chain:
                continue
            seq_id, comp = tokens[seq_i], tokens[comp_i]
            if seq_id in ("", ".", "?") or comp in ("", ".", "?"):
                continue
            key = (tokens[chain_i], seq_id, comp)
            if key in seen:
                continue
            seen.add(key)
            coords.append([float(tokens[x_i]), float(tokens[y_i]), float(tokens[z_i])])
            residue_ids.append(seq_id)
            residue_names.append(comp)
    if not coords:
        raise ValueError(f"No CA atoms found in {path} chain {chain}")
    sequence = "".join(THREE_TO_ONE.get(name.upper(), "X") for name in residue_names)
    return np.asarray(coords, dtype=np.float64), residue_ids, sequence


def _parse_pdb_ca(path: Path, chain: str) -> tuple[np.ndarray, list[str], str]:
    coords: list[list[float]] = []
    residue_ids: list[str] = []
    residue_names: list[str] = []
    seen: set[str] = set()
    with path.open(errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM") or line[12:16].strip() != "CA":
                continue
            if line[21].strip() != chain:
                continue
            res_id = line[22:27].strip()
            if res_id in seen:
                continue
            seen.add(res_id)
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            residue_ids.append(res_id)
            residue_names.append(line[17:20].strip())
    if not coords:
        raise ValueError(f"No CA atoms found in {path} chain {chain}")
    sequence = "".join(THREE_TO_ONE.get(name.upper(), "X") for name in residue_names)
    return np.asarray(coords, dtype=np.float64), residue_ids, sequence


def load_chain(path: Path, chain: str) -> tuple[np.ndarray, list[str], str]:
    """Cα coordinates, residue identifiers and one-letter sequence of one chain (PDB or mmCIF)."""
    path = Path(path)
    if path.suffix.lower() in {".cif", ".mmcif"}:
        return _parse_cif_ca(path, chain)
    return _parse_pdb_ca(path, chain)


def load_predicted_chain(path: Path) -> tuple[np.ndarray, str]:
    """Cα coordinates and sequence of the chain with most Cα atoms (first in the file on a tie)."""
    if Path(path).suffix.lower() not in {".cif", ".mmcif"}:
        counts: dict[str, int] = {}
        with Path(path).open(errors="replace") as handle:
            for line in handle:
                if line.startswith("ATOM") and line[12:16].strip() == "CA":
                    counts[line[21].strip()] = counts.get(line[21].strip(), 0) + 1
        if not counts:
            raise ValueError(f"No CA atoms found in {path}")
        coords, _ids, sequence = load_chain(Path(path), max(counts, key=counts.get))
        return coords, sequence
    counts = {}
    with Path(path).open(errors="replace") as handle:
        in_loop, headers, atom_loop, idx = False, [], False, {}
        for raw in handle:
            line = raw.strip()
            if line == "loop_":
                in_loop, headers, atom_loop, idx = True, [], False, {}
                continue
            if in_loop and line.startswith("_"):
                headers.append(line.split()[0])
                if line.startswith("_atom_site."):
                    atom_loop = True
                continue
            if atom_loop and headers and line and not line.startswith(("#", "_", "loop_")):
                if not idx:
                    idx = {name: i for i, name in enumerate(headers)}
                chain_i = idx.get("_atom_site.auth_asym_id", idx.get("_atom_site.label_asym_id"))
                atom_i = idx.get("_atom_site.label_atom_id", idx.get("_atom_site.auth_atom_id"))
                if chain_i is not None and atom_i is not None:
                    tokens = _tokenize_cif_line(line)
                    if len(tokens) > max(chain_i, atom_i) and tokens[atom_i].upper() == "CA":
                        counts[tokens[chain_i]] = counts.get(tokens[chain_i], 0) + 1
            elif atom_loop and headers and (line.startswith("#") or line == "loop_"):
                break
    if not counts:
        raise ValueError(f"No CA atoms parsed in {path}")
    coords, _ids, sequence = load_chain(Path(path), max(counts, key=counts.get))
    return coords, sequence


def find_openfold3_model(results_root: Path, slug: str) -> Path | None:
    """The rank-1 OpenFold3 model (``seed_*/*_sample_1_model.cif``) for one protein."""
    base = Path(results_root) / slug / "of3" / slug
    if not base.exists():
        return None
    hits = sorted(base.glob("seed_*/*_sample_1_model.cif"))
    if hits:
        return hits[0]
    hits = sorted(base.glob("seed_*/*_sample_*_model.cif"))
    return hits[0] if hits else None


def read_sequence_file(path: Path) -> str:
    """Sequence from a single-record FASTA or a plain-text file."""
    text = Path(path).read_text().strip()
    if text.startswith(">"):
        lines = text.splitlines()
        if sum(line.startswith(">") for line in lines) > 1:
            raise ValueError(f"{path} holds more than one FASTA record; give one sequence per file")
        return "".join(line.strip() for line in lines if line.strip() and not line.startswith(">"))
    return re.sub(r"\s+", "", text)


# --------------------------------------------------------------------------- mapping

def global_alignment(query: str, target: str, match: int = 2, mismatch: int = -1,
                     gap: int = -2) -> dict[int, int]:
    """Needleman-Wunsch alignment; returns ``{query_index: target_index}`` for aligned pairs."""
    m, n = len(query), len(target)
    score = np.zeros((m + 1, n + 1), dtype=np.int32)
    for i in range(1, m + 1):
        score[i, 0] = gap * i
    for j in range(1, n + 1):
        score[0, j] = gap * j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            s = match if query[i - 1] == target[j - 1] else mismatch
            score[i, j] = max(score[i - 1, j - 1] + s, score[i - 1, j] + gap, score[i, j - 1] + gap)
    mapping: dict[int, int] = {}
    i, j = m, n
    while i > 0 and j > 0:
        s = match if query[i - 1] == target[j - 1] else mismatch
        if score[i, j] == score[i - 1, j - 1] + s:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif score[i, j] == score[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    return mapping


def map_sequence_to_structure(sample_sequence: str, structure_sequence: str) -> tuple[dict[int, int], str]:
    """Map sample positions to structure positions by global alignment."""
    return global_alignment(sample_sequence, structure_sequence), "needleman_wunsch_global"

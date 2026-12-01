"""Alignment loading and the alignment-column filter that defines the analysed positions.

For the ProteinGym benchmark the reference (DMS) sequence is aligned to the
first alignment row and replaces it. Columns with more than 30 % gaps are
removed, sequences with less than 20 % identity to the reference are removed,
and reference-gap columns are dropped. The remaining reference residues form
the sequence that every method analyses, and ``position_map[i]`` is the
0-based index of row ``i`` in the reference sequence.

Alignments with more than ``max_sequences`` sequences after filtering are
subsampled with NumPy's global random state; pass ``seed`` to fix it.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
GAP_THRESHOLD = 0.3
MIN_IDENTITY = 0.2
MAX_SEQUENCES = 10000

_FORMATS = {".sto": "stockholm", ".stk": "stockholm", ".stockholm": "stockholm",
            ".fa": "fasta", ".fasta": "fasta", ".faa": "fasta", ".aln": "clustal",
            ".clustal": "clustal", ".a2m": "fasta", ".a3m": "fasta"}


def _read_a3m(path: Path):
    """A3M with insertions (lowercase) removed; keeps rows of the most common length."""
    import warnings

    from Bio import SeqIO
    from Bio.Align import MultipleSeqAlignment
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord

    records = list(SeqIO.parse(str(path), "fasta"))
    if not records:
        raise ValueError(f"No sequences found in A3M file: {path}")
    cleaned = [SeqRecord(Seq(re.sub(r"[a-z]", "", str(r.seq))), id=r.id, description=r.description)
               for r in records]
    lengths = [len(str(r.seq)) for r in cleaned]
    if len(set(lengths)) > 1:
        target = Counter(lengths).most_common(1)[0][0]
        before = len(cleaned)
        cleaned = [r for r in cleaned if len(str(r.seq)) == target]
        warnings.warn(f"A3M rows had different lengths after removing insertions; kept "
                      f"{len(cleaned)}/{before} rows of length {target}")
    return MultipleSeqAlignment(cleaned)


def read_alignment(path: Path, fmt: str = "auto"):
    from Bio import AlignIO

    path = Path(path)
    if fmt == "auto":
        fmt = _FORMATS.get(path.suffix.lower(), "fasta")
    if path.suffix.lower() in (".a3m", ".a2m"):
        return _read_a3m(path)
    return AlignIO.read(str(path), fmt)


def _blosum_aligner():
    from Bio.Align import PairwiseAligner, substitution_matrices

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    return aligner


def _reference_row(reference: str, alignment) -> tuple[np.ndarray, dict[int, int]]:
    """Place ``reference`` into the alignment columns of row 0 by BLOSUM62 global alignment."""
    n_cols = alignment.get_alignment_length()
    first = str(alignment[0].seq).upper()
    ungapped_to_col: dict[int, int] = {}
    k = 0
    for col, aa in enumerate(first):
        if aa not in "-.":
            ungapped_to_col[k] = col
            k += 1
    ungapped = "".join(aa for aa in first if aa not in "-.")
    alignments = _blosum_aligner().align(reference, ungapped)
    if not alignments:
        raise ValueError("Could not align the reference sequence to the first alignment row")
    best = alignments[0]
    row = np.full(n_cols, -1, dtype=np.int8)
    col_to_reference: dict[int, int] = {}
    for (cs, ce), (rs, _re) in zip(best.aligned[0], best.aligned[1]):
        for offset in range(ce - cs):
            col = ungapped_to_col[rs + offset]
            aa = reference[cs + offset].upper()
            if aa in AA_TO_IDX:
                row[col] = AA_TO_IDX[aa]
                col_to_reference[col] = cs + offset
    return row, col_to_reference


def load_and_filter(path: Path, fmt: str = "auto", *, reference: str | None = None,
                    gap_threshold: float = GAP_THRESHOLD, min_identity: float = MIN_IDENTITY,
                    max_sequences: int = MAX_SEQUENCES, seed: int | None = None,
                    ) -> tuple[np.ndarray, str, dict[int, int]]:
    """Integer-encode (0-19, gap -1) and filter an alignment.

    Returns ``(msa[N, L], sequence, position_map)``. ``position_map`` maps each
    retained column to its alignment column, or to its index in ``reference``
    when one is given.
    """
    alignment = read_alignment(path, fmt)
    n_seqs, n_cols = len(alignment), alignment.get_alignment_length()
    msa = np.zeros((n_seqs, n_cols), dtype=np.int8)
    for i, record in enumerate(alignment):
        for j, aa in enumerate(str(record.seq).upper()):
            msa[i, j] = AA_TO_IDX.get(aa, -1)
    col_to_reference = None
    if reference is not None:
        msa[0], col_to_reference = _reference_row(reference, alignment)

    keep_columns = np.mean(msa == -1, axis=0) <= gap_threshold
    msa = msa[:, keep_columns]
    position_map = {i: int(j) for i, j in enumerate(np.where(keep_columns)[0])}

    ref = msa[0]
    ref_present = ref >= 0
    identities = np.zeros(len(msa))
    for i in range(len(msa)):
        both = ref_present & (msa[i] >= 0)
        if np.sum(both) > 0:
            identities[i] = np.mean(msa[i, both] == ref[both])
    keep_rows = identities >= min_identity
    keep_rows[0] = True
    msa = msa[keep_rows]

    if len(msa) > max_sequences:
        draw = np.random.RandomState(seed).choice if seed is not None else np.random.choice
        rows = np.sort(draw(len(msa), max_sequences, replace=False))
        if 0 not in rows:
            rows[0] = 0
        msa = msa[rows]

    ref_gaps = msa[0] < 0
    if ref_gaps.any():
        kept = [i for i, gap in enumerate(ref_gaps) if not gap]
        msa = msa[:, ~ref_gaps]
        position_map = {i: position_map[j] for i, j in enumerate(kept) if j in position_map}
    sequence = "".join(AMINO_ACIDS[a] for a in msa[0] if a >= 0)

    if col_to_reference is not None:
        position_map = {i: col_to_reference[c] for i, c in position_map.items()
                        if col_to_reference.get(int(c)) is not None}
    return msa, sequence, position_map


@dataclass
class FilteredAlignment:
    sequence: str          # analysed residues
    position_map: np.ndarray  # row -> 0-based reference index
    msa: np.ndarray        # [N, L] encoded alignment of the analysed columns
    reference: str
    gap_threshold: float


def _subsequence(reference: str, sub: str) -> list[int] | None:
    indices, j = [], 0
    for i, c in enumerate(reference):
        if j < len(sub) and c.upper() == sub[j].upper():
            indices.append(i)
            j += 1
    return indices if j == len(sub) else None


def filtered_alignment(reference: str, msa_path: Path, fmt: str = "auto",
                       gap_threshold: float = GAP_THRESHOLD, min_identity: float = MIN_IDENTITY,
                       max_sequences: int = MAX_SEQUENCES, seed: int | None = None) -> FilteredAlignment:
    """Analysed sequence, its reference positions and the matching alignment columns."""
    msa, sequence, raw_map = load_and_filter(msa_path, fmt, reference=reference,
                                             gap_threshold=gap_threshold, min_identity=min_identity,
                                             max_sequences=max_sequences, seed=seed)
    columns = np.array([raw_map[i] for i in range(len(sequence))], dtype=int)
    if columns.max() < len(reference) and columns.min() >= 0 and \
            "".join(reference[i] for i in columns).upper() == sequence.upper():
        indices = columns.copy()
    else:
        found = _subsequence(reference, sequence)
        if found is not None and len(found) == len(sequence):
            indices = np.array(found, dtype=int)
        else:
            alignments = _blosum_aligner().align(reference, sequence)
            if not alignments:
                raise ValueError("Reference and alignment sequence could not be aligned")
            pairs = [(cs + o, fs + o)
                     for (cs, ce), (fs, _fe) in zip(alignments[0].aligned[0], alignments[0].aligned[1])
                     for o in range(ce - cs)]
            pairs = [(c, f) for c, f in pairs if reference[c].upper() == sequence[f].upper()]
            if not pairs:
                raise ValueError("No identical aligned positions between reference and alignment")
            indices = np.array([c for c, _ in pairs], dtype=int)
            kept = np.array([f for _, f in pairs], dtype=int)
            if not np.all(np.diff(indices) > 0):
                raise ValueError("Aligned reference indices are not increasing")
            sequence = "".join(sequence[f] for f in kept)
            msa = msa[:, kept]
    if "".join(reference[i] for i in indices) != sequence:
        raise ValueError("reference[position_map] does not equal the analysed sequence")
    return FilteredAlignment(sequence, indices, msa, reference, gap_threshold)


def save_filtered(result: FilteredAlignment, directory: Path, name: str) -> tuple[Path, Path]:
    """Write ``<name>_filtered_sequence.txt`` and ``<name>_filtered_position_map.json``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seq_file = directory / f"{name}_filtered_sequence.txt"
    map_file = directory / f"{name}_filtered_position_map.json"
    seq_file.write_text(result.sequence)
    map_file.write_text(json.dumps({
        "indices": result.position_map.tolist(), "canonical_length": len(result.reference),
        "method_length": len(result.position_map), "gap_threshold": result.gap_threshold,
        "coverage": len(result.position_map) / len(result.reference)}, indent=2))
    return seq_file, map_file

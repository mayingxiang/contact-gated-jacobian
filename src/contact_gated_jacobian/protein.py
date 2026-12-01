"""Run the contact-gated Jacobian on one protein.

Inputs: a sequence and a predicted (or experimental) structure of that sequence.
Outputs, in ``output_dir``:

* ``esmc/esmc_data.npy``   ESM-C coupling bundle (the categorical Jacobian is cached in ``esmc/jacobian.npy``)
* ``contacts.npy``         binary Cα contact map (<= 8 Å, |i - j| > 3)
* ``gated_coupling.npy``   ``J ⊙ (1 + α C)``
* ``sectors.json`` / ``sectors.tsv``   sectors of the gated and ungated couplings
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .core.gate import ALPHA, soft_gate
from .core.readout import N_SECTORS, THRESHOLD_STD, extract_sectors
from .core.structure import contact_map, global_alignment, load_chain, load_predicted_chain
from .pipeline.bundles import readout_bundle


def structure_contacts(structure: Path, sequence: str, chain: str | None = None) -> tuple[np.ndarray, float]:
    """Contact map re-indexed onto ``sequence`` (residues absent from the structure get no contacts)."""
    coords, structure_sequence = (load_chain(structure, chain)[0::2] if chain else load_predicted_chain(structure))
    contacts = contact_map(coords)
    if structure_sequence == sequence:
        return contacts.astype(np.float64), 1.0
    mapping = global_alignment(sequence, structure_sequence)
    rows = np.array(sorted(mapping))
    out = np.zeros((len(sequence), len(sequence)))
    if rows.size:
        cols = np.array([mapping[r] for r in rows])
        out[np.ix_(rows, rows)] = contacts[np.ix_(cols, cols)]
    return out, float(rows.size / len(sequence))


def run(sequence: str, structure: Path, output_dir: Path, *, chain: str | None = None, alpha: float = ALPHA,
        n_sectors: int = N_SECTORS, threshold: float = THRESHOLD_STD, device: str = "cuda",
        min_coverage: float = 0.5) -> dict:
    from .models import esmc

    output_dir = Path(output_dir)
    sequence = sequence.strip().upper()
    contacts, coverage = structure_contacts(Path(structure), sequence, chain)
    if coverage < min_coverage:
        raise ValueError(f"only {coverage:.0%} of the sequence maps to the structure (minimum {min_coverage:.0%})")
    esmc.run(sequence, output_dir / "esmc", device=device, position_map=np.arange(len(sequence)),
             canonical_sequence=sequence, name=output_dir.name)
    bundle = np.load(output_dir / "esmc" / "esmc_data.npy", allow_pickle=True).item()
    coupling = np.asarray(bundle["coupling"], dtype=np.float64)
    np.fill_diagonal(coupling, 0.0)
    np.fill_diagonal(contacts, 0.0)
    gated = soft_gate(coupling, contacts, alpha)
    results = {}
    for name, matrix in (("gated", gated), ("ungated", coupling)):
        vectors = readout_bundle(matrix, bundle, convention="jacobian")["eigenvectors"]
        sectors = extract_sectors(np.asarray(vectors, dtype=np.float64), n_sectors, threshold)
        results[name] = [[int(i) + 1 for i in s] for s in sectors]
    np.save(output_dir / "contacts.npy", contacts.astype(np.int8))
    np.save(output_dir / "gated_coupling.npy", gated.astype(np.float32))
    summary = {"length": len(sequence), "structure": str(structure), "structure_coverage": coverage,
               "alpha": alpha, "n_sectors": n_sectors, "threshold_sd": threshold,
               "n_contacts": int(np.triu(contacts > 0, 1).sum()), "residue_numbering": "1-based sequence positions",
               "sectors": results}
    (output_dir / "sectors.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output_dir / "sectors.tsv").open("w") as handle:
        handle.write("coupling\tsector\tposition\tresidue\n")
        for name, sectors in results.items():
            for k, sector in enumerate(sectors, 1):
                for position in sector:
                    handle.write(f"{name}\t{k}\t{position}\t{sequence[position - 1]}\n")
    return summary

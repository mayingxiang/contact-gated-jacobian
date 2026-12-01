"""Gate and read out a synthetic coupling on CPU (no model weights needed).

A random symmetric "coupling" carries a weak block of extra coupling at residues
30-44; a helical chain supplies the contact map. Gating with the contacts
concentrates the leading sector on the block.

    python examples/synthetic_demo.py
"""

from __future__ import annotations

import numpy as np

from contact_gated_jacobian.core.gate import soft_gate
from contact_gated_jacobian.core.readout import apc, eigenmodes, extract_sectors
from contact_gated_jacobian.core.structure import contact_map


def main() -> None:
    rng = np.random.default_rng(0)
    length = 120
    t = np.arange(length)
    coords = np.stack([2.3 * np.cos(np.deg2rad(100) * t), 2.3 * np.sin(np.deg2rad(100) * t), 1.5 * t], axis=1)
    coords[30:45] = coords[30:45].mean(axis=0) + rng.normal(scale=3.0, size=(15, 3))  # a compact cluster
    contacts = contact_map(coords).astype(float)

    coupling = np.abs(rng.normal(size=(length, length)))
    coupling = (coupling + coupling.T) / 2
    coupling[30:45, 30:45] += 0.6
    np.fill_diagonal(coupling, 0.0)

    for name, matrix in (("ungated", coupling), ("gated (alpha = 5)", soft_gate(coupling, contacts, 5.0))):
        vectors, _ = eigenmodes(apc(matrix, zero_input_diagonal=True))
        sectors = extract_sectors(vectors, n_sectors=5, threshold_std=1.5)
        inside = [len(set(s.tolist()) & set(range(30, 45))) for s in sectors]
        print(f"{name:>18}: sector sizes {[len(s) for s in sectors]}, residues in the block {inside}")


if __name__ == "__main__":
    main()

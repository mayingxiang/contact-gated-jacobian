"""ESMFold2 single-sequence structures and contact maps (geometry comparison).

Each protein's ESM-C sequence is folded with ESMFold2 (Biohub ``esm`` 3.3.0,
weights ``biohub/ESMFold2``; 3 recycling loops, 40 sampling steps, one
diffusion sample, seed 0). Contacts are Cα pairs closer than 8 Å with sequence
separation of at least 4, the OF3 rule; ``min_separation=1`` keeps the
neighbouring pairs |i - j| <= 3 as in the original sensitivity analysis.
Because the folded sequence is the ESM-C sequence, the map shares its indexing.
The reported rule is written as method ``esmfold2``; another rule is written as
``esmfold2_minsep<k>`` from the same folded structure, without folding again.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np

MODEL = "biohub/ESMFold2"
THRESHOLD = 8.0
MIN_SEPARATION = 4


def contacts_from_mmcif(mmcif_text: str, threshold: float = THRESHOLD,
                        min_separation: int = MIN_SEPARATION) -> tuple[np.ndarray, int]:
    """Binary int8 contact map (Cα distance < ``threshold``, |i - j| >= ``min_separation``)."""
    import biotite.structure.io.pdbx as pdbx

    atoms = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(mmcif_text)), model=1)
    coords = np.asarray(atoms[atoms.atom_name == "CA"].coord, dtype=np.float64)
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    contacts = (distances < float(threshold)).astype(np.int8)
    np.fill_diagonal(contacts, 0)
    if min_separation > 1:
        i, j = np.indices(contacts.shape)
        contacts[np.abs(i - j) < min_separation] = 0
    return contacts, int(coords.shape[0])


def load_model():
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

    return ESMFold2Model.from_pretrained(MODEL).cuda().eval()


def fold(model, sequence: str, num_loops: int = 3, num_sampling_steps: int = 40,
         min_separation: int = MIN_SEPARATION) -> tuple[np.ndarray, int, float, str]:
    """Fold one sequence; returns ``(contacts, length, mean pLDDT, mmCIF text)``."""
    import torch
    from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput

    request = StructurePredictionInput(sequences=[ProteinInput(id="A", sequence=sequence)])
    with torch.no_grad():
        result = ESMFold2InputBuilder().fold(model, request, num_loops=num_loops,
                                             num_sampling_steps=num_sampling_steps,
                                             num_diffusion_samples=1, seed=0)
    mmcif = result.complex.to_mmcif()
    contacts, length = contacts_from_mmcif(mmcif, THRESHOLD, min_separation)
    return contacts, length, float(result.plddt.mean()), mmcif


def method_name(min_separation: int = MIN_SEPARATION) -> str:
    """``esmfold2`` for the reported rule; ``esmfold2_minsep<k>`` otherwise, so both rules can coexist."""
    return "esmfold2" if min_separation == MIN_SEPARATION else f"esmfold2_minsep{min_separation}"


def saved_model(protein_dir: Path) -> Path | None:
    """An mmCIF already written by :func:`write_bundle` for this protein under any contact rule."""
    hits = sorted(Path(protein_dir).glob("esmfold2*/esmfold2_model.cif"))
    return hits[0] if hits else None


def saved_plddt(protein_dir: Path) -> float:
    path = saved_model(protein_dir)
    return float(json.loads((path.parent / "results.json").read_text())["plddt"])


def write_bundle(output_dir: Path, contacts: np.ndarray, sequence: str, position_map, plddt: float,
                 min_separation: int = MIN_SEPARATION, mmcif: str | None = None, method: str = "esmfold2") -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rule = f"ca_lt_{THRESHOLD:g}A_min_sep_{min_separation}"
    np.save(output_dir / f"{method}_data.npy", {
        "matrix": contacts.astype(np.int8), "position_map": position_map, "sequence": sequence,
        "plddt": plddt, "source": "esmfold2_single_seq", "contact_rule": rule}, allow_pickle=True)
    if mmcif is not None:
        (output_dir / "esmfold2_model.cif").write_text(mmcif)
    (output_dir / "results.json").write_text(json.dumps({
        "L": int(contacts.shape[0]), "plddt": plddt, "n_contacts": int(contacts.sum() // 2),
        "contact_rule": rule}, indent=2))

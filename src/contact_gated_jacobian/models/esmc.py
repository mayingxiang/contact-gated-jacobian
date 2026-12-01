"""ESM-C categorical Jacobian coupling.

``J[i, a, j, b] = logit(j, b | X(i -> a)) - logit(j, b | X)`` for every position
``i`` and each of the 19 substitutions ``a``, computed on the wild-type sequence
without masking. The tensor is symmetrized, ``(J + J.permute(2, 3, 0, 1)) / 2``,
and the Frobenius norm over the two amino-acid axes gives the L x L coupling.

Requires the EvolutionaryScale ``esm`` package (3.2.3 was used) and, in
practice, a CUDA GPU: one forward pass per substitution, L x 19 in total.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from ..core.readout import apc, eigenmodes

MODEL_NAME = "esmc_600m"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# ESM-C vocabulary token IDs of the 20 standard amino acids.
AA_TO_TOKEN = {
    "A": 5, "C": 23, "D": 13, "E": 9, "F": 18, "G": 6, "H": 21, "I": 12, "K": 15, "L": 4,
    "M": 20, "N": 17, "P": 14, "Q": 16, "R": 10, "S": 8, "T": 11, "V": 7, "W": 22, "Y": 19,
}
AA_TOKEN_IDS = [AA_TO_TOKEN[aa] for aa in AMINO_ACIDS]


def resolve_device(device: str) -> str:
    """Return ``device`` after checking it exists; a missing GPU is an error, not a CPU fallback."""
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; pass --device cpu to run on CPU")
    return device


def load_model(model_name: str = MODEL_NAME, device: str = "cuda"):
    """Load an ESM-C checkpoint in eval mode."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from esm.models.esmc import ESMC

    device = resolve_device(device)
    model = ESMC.from_pretrained(model_name)
    if device != "cpu":
        model = model.to(device)
    model.eval()
    return model


def categorical_jacobian(model, sequence: str, device: str = "cuda",
                         mutation_batch_size: int = 19, verbose: bool = True):
    """Full categorical Jacobian, a float32 ``torch.Tensor`` of shape (L, 20, L, 20) on CPU.

    The row of the wild-type amino acid at each position stays zero.
    """
    import torch

    length = len(sequence)
    for i, aa in enumerate(sequence):
        if aa not in AA_TO_TOKEN:
            raise ValueError(f"Invalid amino acid '{aa}' at position {i}")
    wt_tokens = torch.tensor([model.tokenizer.encode(sequence)], device=device, dtype=torch.long)
    with torch.inference_mode():
        wt_logits = model.forward(sequence_tokens=wt_tokens).sequence_logits[0, 1:length + 1, AA_TOKEN_IDS]
    jacobian = torch.zeros(length, 20, length, 20, device=device, dtype=torch.float32)
    wt_vector = wt_tokens[0]
    start = time.time()
    for i in range(length):
        mutants = [a for a, aa in enumerate(AMINO_ACIDS) if aa != sequence[i]]
        tokens = [AA_TOKEN_IDS[a] for a in mutants]
        for s in range(0, len(mutants), mutation_batch_size):
            batch_mutants = mutants[s:s + mutation_batch_size]
            batch = wt_vector.repeat(len(batch_mutants), 1)
            batch[:, i + 1] = torch.tensor(tokens[s:s + mutation_batch_size], device=device, dtype=torch.long)
            with torch.inference_mode():
                logits = model.forward(sequence_tokens=batch).sequence_logits[:, 1:length + 1, AA_TOKEN_IDS]
            jacobian[i, batch_mutants, :, :] = (logits - wt_logits.unsqueeze(0)).float()
        if verbose and (i + 1) % 10 == 0:
            rate = (i + 1) / max(time.time() - start, 1e-9)
            print(f"  position {i + 1}/{length}  ({rate:.1f} positions/s)", flush=True)
    return jacobian.cpu()


def coupling_from_jacobian(jacobian) -> np.ndarray:
    """Symmetrize and take the Frobenius norm over the amino-acid axes: (L, L) float32."""
    import torch

    symmetric = (jacobian + jacobian.permute(2, 3, 0, 1)) / 2
    return torch.sqrt((symmetric ** 2).sum(dim=(1, 3))).numpy()


def esmc_bundle(coupling: np.ndarray, sequence: str, position_map: np.ndarray | None = None,
                canonical_sequence: str | None = None) -> dict:
    """Standard ESM-C bundle: raw coupling, APC (diagonal zeroed first) and all eigenmodes."""
    corrected = apc(coupling, zero_input_diagonal=True)
    vectors, values = eigenmodes(corrected)
    bundle = {"coupling": coupling, "coupling_apc": corrected, "eigenvectors": vectors,
              "eigenvalues": values, "sequence": sequence}
    if position_map is not None:
        if canonical_sequence is not None and "".join(canonical_sequence[i] for i in position_map) != sequence:
            raise ValueError("canonical_sequence[position_map] does not equal the sequence")
        bundle["position_map"] = np.asarray(position_map, dtype=int)
    if canonical_sequence is not None:
        bundle["canonical_sequence"] = canonical_sequence
    return bundle


def run(sequence: str, output_dir: Path, *, device: str = "cuda", model_name: str = MODEL_NAME,
        position_map: np.ndarray | None = None, canonical_sequence: str | None = None,
        name: str = "") -> dict:
    """Compute (or reuse a saved ``jacobian.npy``) and write the ``esmc`` bundle into ``output_dir``.

    A saved Jacobian is reused only when ``jacobian.json`` next to it records the
    same sequence and model; a Jacobian without that record, or with a different
    one, stops the run instead of risking a mix of proteins.
    """
    import hashlib

    import torch

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved, identity = output_dir / "jacobian.npy", output_dir / "jacobian.json"
    key = {"model": model_name, "length": len(sequence),
           "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest()}
    if saved.exists():
        recorded = json.loads(identity.read_text()) if identity.exists() else None
        if recorded is None:
            raise ValueError(f"{saved} has no jacobian.json recording its sequence and model, so it cannot be "
                             "verified; delete it or use a new output directory")
        if recorded != key:
            raise ValueError(f"{saved} was computed for a different sequence or model; use a new output directory")
        jacobian = torch.from_numpy(np.load(saved))
        if jacobian.shape[0] != len(sequence):
            raise ValueError(f"{saved} has length {jacobian.shape[0]}, the sequence has {len(sequence)}")
    else:
        model = load_model(model_name, device)
        jacobian = categorical_jacobian(model, sequence, device=device)
        identity.write_text(json.dumps(key, indent=1))  # written first: a Jacobian file never lacks its record
        partial = output_dir / "jacobian.partial.npy"
        np.save(partial, jacobian.numpy())
        partial.replace(saved)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    coupling = coupling_from_jacobian(jacobian)
    if coupling.shape[0] != len(sequence):
        raise ValueError(f"coupling has {coupling.shape[0]} rows for a sequence of length {len(sequence)}")
    bundle = esmc_bundle(coupling, sequence, position_map, canonical_sequence)
    np.save(output_dir / "esmc_data.npy", bundle)
    metadata = {"protein": name, "model": model_name, "sequence_length": len(sequence),
                "timestamp": datetime.now().isoformat(), "apc_input_diagonal": "zeroed_before_means",
                "n_eigenmodes": int(len(bundle["eigenvalues"])),
                "top_eigenvalues": np.asarray(bundle["eigenvalues"][:10]).tolist()}
    (output_dir / "results.json").write_text(json.dumps(metadata, indent=2))
    return metadata

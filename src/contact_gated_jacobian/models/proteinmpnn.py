"""ProteinMPNN synthetic alignment designed on the OpenFold3 backbone.

256 sequences are sampled at temperature 0.1 with the vanilla ``v_48_020``
weights (``torch.manual_seed(42)`` before sampling). Requires the ProteinMPNN
repository (``protein_mpnn_utils`` importable) and a CUDA GPU.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
N_SEQUENCES = 256
TEMPERATURE = 0.1
SEED = 42


def cif_to_pdb(cif_path: Path, pdb_path: Path) -> None:
    """Write model 1 of an mmCIF as PDB (ProteinMPNN reads PDB)."""
    import biotite.structure.io.pdb as pdb
    import biotite.structure.io.pdbx as pdbx

    structure = pdbx.get_structure(pdbx.CIFFile.read(str(cif_path)), model=1)
    out = pdb.PDBFile()
    out.set_structure(structure)
    Path(pdb_path).parent.mkdir(parents=True, exist_ok=True)
    out.write(str(pdb_path))


def sample_alignment(pdb_file: Path, weights: Path, n_sequences: int = N_SEQUENCES,
                     temperature: float = TEMPERATURE, chain_id: str = "A",
                     device: str = "cuda", seed: int = SEED) -> tuple[np.ndarray, list[str], dict]:
    """Sample designed sequences; returns ``(msa[N, L] int8, sequences, metadata)``."""
    import torch
    from protein_mpnn_utils import ProteinMPNN, _S_to_seq, parse_PDB, tied_featurize

    if not Path(weights).exists():
        raise FileNotFoundError(f"ProteinMPNN weights not found: {weights}")
    start = time.time()
    parsed = parse_PDB(str(pdb_file), ca_only=False)
    chains = [item[-1:] for item in list(parsed[0]) if item[:9] == "seq_chain"]
    designed = [chain_id] if chain_id and chain_id in chains else chains
    fixed = [c for c in chains if c not in designed]
    chain_dict = {parsed[0]["name"]: (designed, fixed)}

    checkpoint = torch.load(str(weights), map_location=device)
    model = ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128,
                        hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                        augment_eps=0.0, k_neighbors=checkpoint.get("num_edges", 48))
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    torch.manual_seed(seed)
    (X, S, mask, _lengths, chain_M, chain_encoding_all, _cl, _vl, _ml, _mcl, chain_M_pos,
     omit_AA_mask, residue_idx, _dm, _tied, pssm_coef, pssm_bias, _pssm_lo, bias_by_res_all,
     _tb) = tied_featurize([copy.deepcopy(parsed[0])], device, chain_dict, ca_only=False)
    no_bias = np.zeros(21)
    sequences = []
    with torch.no_grad():
        for _ in range(n_sequences):
            randn = torch.randn(chain_M.shape, device=X.device)
            sample = model.sample(X, randn, S, chain_M, chain_encoding_all, residue_idx, mask=mask,
                                  temperature=temperature, omit_AAs_np=no_bias, bias_AAs_np=no_bias,
                                  chain_M_pos=chain_M_pos, omit_AA_mask=omit_AA_mask,
                                  pssm_coef=pssm_coef, pssm_bias=pssm_bias, pssm_multi=0.0,
                                  pssm_log_odds_flag=False, pssm_log_odds_mask=None,
                                  pssm_bias_flag=False, bias_by_res=bias_by_res_all)
            sequences.append(_S_to_seq(sample["S"][0], chain_M[0]))
    length = len(sequences[0])
    msa = np.zeros((len(sequences), length), dtype=np.int8)
    for i, seq in enumerate(sequences):
        for j, aa in enumerate(seq[:length]):
            msa[i, j] = AA_TO_IDX.get(aa, -1)
    metadata = {"method": "proteinmpnn", "weights": Path(weights).name, "pdb_file": str(pdb_file),
                "n_sequences": len(sequences), "temperature": temperature, "chain_id": chain_id,
                "sequence_length": length, "seed": seed, "elapsed_seconds": time.time() - start}
    return msa, sequences, metadata


def write_alignment(output_dir: Path, msa: np.ndarray, sequences: list[str], metadata: dict) -> Path:
    path = Path(output_dir) / "mpnn_msa.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, {"msa_matrix": msa, "sequence": sequences[0] if sequences else "", "meta": metadata},
            allow_pickle=True)
    return path

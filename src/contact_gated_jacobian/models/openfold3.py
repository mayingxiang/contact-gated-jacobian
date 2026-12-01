"""OpenFold3 structure prediction and its pair-representation comparator.

Structures are predicted with OpenFold3 0.3.1 (checkpoint ``of3_ft3_v1.pt``)
through ``run_openfold predict`` with templates disabled. A query-only A3M is
listed in the query JSON, but OpenFold3 0.3.1 retrieves alignments from the
ColabFold MMseqs2 server for every target and uses those; every reported
OpenFold3 structure is therefore alignment-based. :func:`msa_provenance` reads
the resolved ``experiment_config.json`` of a run to confirm this.

The rank-1 model (``seed_*/<name>_sample_1_model.cif``) supplies the contact
map used by the gate (see :mod:`contact_gated_jacobian.pipeline.bundles`).

The ``of3`` comparator bundle is the Frobenius norm of the 128-channel trunk
pair representation ``zij_trunk``, symmetrized with a zero diagonal and
eigendecomposed without APC.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

QUERY_SEED = 1


def write_query(name: str, sequence: str, query_json: Path, a3m_path: Path) -> Path:
    """Write the OpenFold3 query JSON (one protein chain, seed 1) and its query-only A3M."""
    a3m_path, query_json = Path(a3m_path), Path(query_json)
    a3m_path.parent.mkdir(parents=True, exist_ok=True)
    a3m_path.write_text(f">{name}\n{sequence}\n")
    query = {"seeds": [QUERY_SEED], "queries": {name: {"chains": [{
        "molecule_type": "protein", "chain_ids": ["A"], "sequence": sequence,
        "main_msa_file_paths": [str(a3m_path.resolve())]}]}}}
    query_json.parent.mkdir(parents=True, exist_ok=True)
    query_json.write_text(json.dumps(query, indent=2))
    return query_json


def predict(query_json: Path, output_dir: Path, runner_yaml: Path, checkpoint: Path) -> None:
    """Run ``run_openfold predict`` (must be on PATH in the OpenFold3 environment)."""
    for path, label in ((runner_yaml, "runner YAML"), (checkpoint, "checkpoint")):
        if not Path(path).exists():
            raise FileNotFoundError(f"OpenFold3 {label} not found: {path}")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    subprocess.run(["run_openfold", "predict", "--query_json", str(query_json),
                    "--output_dir", str(output_dir), "--runner_yaml", str(runner_yaml),
                    "--inference_ckpt_path", str(checkpoint), "--use_templates=false"], check=True)


def pair_matrix(run_dir: Path) -> tuple[np.ndarray, dict]:
    """Frobenius norm over channels of ``zij_trunk`` from the first ``*_latent_output.pt``."""
    import torch

    run_dir = Path(run_dir)
    files = sorted(run_dir.glob("*_latent_output.pt")) or sorted(run_dir.glob("**/*_latent_output.pt"))
    if not files:
        raise FileNotFoundError(f"No *_latent_output.pt under {run_dir}; set write_latent_outputs: true")
    latent = torch.load(files[0], map_location="cpu")
    if "zij_trunk" not in latent:
        raise ValueError(f"{files[0]} has no zij_trunk (keys: {list(latent)})")
    pair = latent["zij_trunk"].numpy()
    while pair.ndim > 3:
        pair = pair[0]
    return np.sqrt(np.sum(pair ** 2, axis=-1)), {"source_file": str(files[0]), "pair_channels": int(pair.shape[-1])}


def of3_bundle(matrix: np.ndarray, sequence: str, position_map: np.ndarray | None,
               canonical_sequence: str | None) -> dict:
    """Pair-representation comparator bundle: symmetric, zero diagonal, all eigenvectors."""
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 0)
    sym = (matrix + matrix.T) / 2
    np.fill_diagonal(sym, 0)
    values, vectors = np.linalg.eigh(sym)
    order = np.argsort(values)[::-1]
    bundle = {"matrix": matrix, "eigenvectors": vectors[:, order], "eigenvalues": values[order],
              "sequence": sequence}
    if position_map is not None:
        bundle["position_map"] = np.asarray(position_map, dtype=int)
    if canonical_sequence is not None:
        bundle["canonical_sequence"] = canonical_sequence
    return bundle


def run(name: str, run_dir: Path, sequence: str, output_dir: Path,
        position_map: np.ndarray | None = None, canonical_sequence: str | None = None) -> dict:
    """Write ``of3_data.npy`` for a finished OpenFold3 run whose query was ``sequence``."""
    matrix, info = pair_matrix(run_dir)
    if matrix.shape[0] != len(sequence):
        raise ValueError(f"pair matrix has {matrix.shape[0]} positions, query sequence has {len(sequence)}")
    if position_map is not None and canonical_sequence is not None and \
            "".join(canonical_sequence[i] for i in position_map) != sequence:
        raise ValueError("canonical_sequence[position_map] does not equal the query sequence")
    bundle = of3_bundle(matrix, sequence, position_map, canonical_sequence)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "of3_data.npy", bundle)
    metadata = {"protein": name, "timestamp": datetime.now().isoformat(), "method": "of3",
                "sequence_length": int(matrix.shape[0]), **info}
    (output_dir / "results.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def msa_provenance(run_dir: Path) -> dict:
    """Alignment source recorded in a run's resolved ``experiment_config.json`` and query set."""
    run_dir = Path(run_dir)
    configs = sorted(run_dir.rglob("experiment_config.json"))
    if not configs:
        raise FileNotFoundError(f"No experiment_config.json under {run_dir}")
    config = json.loads(configs[0].read_text())

    def find(obj, key):
        if isinstance(obj, dict):
            if key in obj:
                return obj[key]
            for value in obj.values():
                found = find(value, key)
                if found is not None:
                    return found
        return None

    paths = []
    for query_set in sorted(run_dir.rglob("inference_query_set.json")):
        for query in json.loads(query_set.read_text()).get("queries", {}).values():
            for chain in query.get("chains", []):
                paths.extend(chain.get("main_msa_file_paths") or [])
    return {"experiment_config": str(configs[0]), "use_msa_server": find(config, "use_msa_server"),
            "server_url": find(config, "server_url"), "main_msa_file_paths": paths}

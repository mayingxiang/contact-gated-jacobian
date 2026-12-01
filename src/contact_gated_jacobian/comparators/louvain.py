"""Louvain community detection as an alternative to eigenvector sectors.

The APC-corrected ESM-C coupling (``coupling_apc`` of the ``esmc`` bundle) is
made non-negative and symmetric with a zero diagonal and partitioned with
``networkx`` Louvain (resolution 1.0, seed 0). Communities with fewer than 4
residues or more than 60 % of the residues are dropped; the rest are ranked by
mean within-community coupling and up to eight are kept as sectors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.bundle import position_map, save_bundle

MIN_SIZE = 4
MAX_FRACTION = 0.6
TOP_K = 8
RESOLUTION = 1.0


def _weights(matrix: np.ndarray) -> np.ndarray:
    w = np.abs(np.asarray(matrix, dtype=np.float64))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    return w


def _density(w: np.ndarray, community: np.ndarray) -> float:
    m = len(community)
    if m < 2:
        return 0.0
    return float(w[np.ix_(community, community)].sum() / (m * (m - 1)))


def louvain_sectors(matrix: np.ndarray, resolution: float = RESOLUTION, seed: int = 0,
                    min_size: int = MIN_SIZE, max_fraction: float = MAX_FRACTION,
                    top_k: int = TOP_K) -> list[np.ndarray]:
    import networkx as nx

    w = _weights(matrix)
    graph_input = np.abs(np.asarray(w, dtype=np.float64))
    np.fill_diagonal(graph_input, 0.0)
    communities = nx.community.louvain_communities(nx.from_numpy_array(graph_input), weight="weight",
                                                   resolution=resolution, seed=seed)
    communities = [np.array(sorted(c), dtype=np.int64) for c in communities]
    n = w.shape[0]
    max_size = max(min_size, int(np.floor(max_fraction * n))) if max_fraction else n
    kept = [c for c in communities if min_size <= len(c) <= max_size]
    kept.sort(key=lambda c: _density(w, c), reverse=True)
    return kept[:top_k] if top_k and top_k > 0 else kept


def louvain_bundle(results_root: Path, slug: str) -> str:
    esmc_path = Path(results_root) / slug / "esmc" / "esmc_data.npy"
    if not esmc_path.exists():
        return "no_esmc_bundle"
    esmc = np.load(esmc_path, allow_pickle=True).item()
    vectors = np.asarray(esmc["eigenvectors"], dtype=np.float32)
    corrected = np.asarray(esmc["coupling_apc"], dtype=np.float64)
    if corrected.shape[0] != vectors.shape[0]:
        return "length_mismatch"
    sectors = louvain_sectors(corrected)
    values = esmc.get("eigenvalues")
    bundle = {
        "eigenvectors": vectors,
        "eigenvalues": (np.asarray(values, dtype=np.float32) if values is not None
                        else np.arange(vectors.shape[1], 0, -1, dtype=np.float32)),
        "matrix": corrected.astype(np.float32), "sequence": esmc.get("sequence"),
        "canonical_sequence": esmc.get("canonical_sequence", esmc.get("sequence")),
        "position_map": position_map(esmc),
        "precomputed_sectors": [s.astype(np.int64).tolist() for s in sectors],
    }
    save_bundle(Path(results_root) / slug / "esmc_louvain", "esmc_louvain", bundle, {
        "method": "esmc_louvain", "algorithm": "louvain", "algorithm_opts": {"resolution": RESOLUTION},
        "selection": {"min_size": MIN_SIZE, "max_frac": MAX_FRACTION, "top_k": TOP_K, "sort_by": "density"},
        "n_sectors": len(sectors), "sector_sizes": [len(s) for s in sectors]})
    return "ok" if sectors else "ok_empty"

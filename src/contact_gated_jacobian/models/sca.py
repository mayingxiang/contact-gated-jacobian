"""Statistical coupling analysis (SCA) comparator.

Robinson-Robinson background frequencies, sequence reweighting at 80 % identity,
conservation-weighted covariance collapsed by the Frobenius norm, significant
modes chosen against column-shuffled alignments, and an ICA rotation of the
significant eigenvectors (Halabi et al. 2009; Rivoire et al. 2016).

Two steps use NumPy's global random state and were unseeded in the reported
runs: reweighting of alignments with more than 5,000 sequences (a 1,000-sequence
sample is used) and the 100 shuffled alignments when ``random_seed`` is None.
"""

from __future__ import annotations

import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from ..core.msa import filtered_alignment, save_filtered

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
BACKGROUND = {
    "A": 0.0777, "R": 0.0531, "N": 0.0406, "D": 0.0543, "C": 0.0149,
    "Q": 0.0408, "E": 0.0633, "G": 0.0686, "H": 0.0222, "I": 0.0591,
    "L": 0.0966, "K": 0.0595, "M": 0.0238, "F": 0.0405, "P": 0.0489,
    "S": 0.0694, "T": 0.0555, "W": 0.0118, "Y": 0.0311, "V": 0.0675,
}
BACKGROUND_ARRAY = np.array([BACKGROUND[aa] for aa in AMINO_ACIDS])


def sequence_weights(msa: np.ndarray, identity: float = 0.8) -> tuple[np.ndarray, float]:
    """Weight 1 / (number of sequences >= ``identity`` identical over shared non-gap positions)."""
    n, _ = msa.shape
    if n > 5000:
        sample_size = min(1000, n)
        sample = msa[np.random.choice(n, sample_size, replace=False)]
        weights = np.ones(n)
        for i in range(n):
            columns = (msa[i] >= 0) & (sample >= 0).any(axis=0)
            if np.sum(columns) == 0:
                weights[i] = 1.0
                continue
            similar = np.mean(msa[i:i + 1, columns] == sample[:, columns], axis=1)
            weights[i] = 1.0 / max(1, np.sum(similar >= identity) * n / sample_size)
    else:
        weights = np.zeros(n)
        for i in range(n):
            both = (msa[i] >= 0) & (msa >= 0)
            denominators = np.sum(both, axis=1)
            matches = np.sum((msa == msa[i]) & both, axis=1)
            similar = np.divide(matches, denominators, out=np.zeros(n, dtype=np.float64),
                                where=denominators > 0)
            weights[i] = 1.0 / max(1, np.sum(similar >= identity))
    return weights, float(np.sum(weights))


def frequencies(msa: np.ndarray, weights: np.ndarray | None = None, pseudocount: float = 0.5) -> np.ndarray:
    """Weighted single-site frequencies [L, 20] mixed with the background by ``pseudocount``."""
    n, length = msa.shape
    weights = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    f = np.zeros((length, 20), dtype=np.float64)
    for i in range(length):
        column = msa[:, i]
        present = column >= 0
        if np.any(present):
            w = weights[present]
            counts = np.bincount(column[present], weights=w, minlength=20).astype(np.float64)
            total = float(np.sum(w))
            f[i] = ((1.0 - pseudocount) * (counts / total) + pseudocount * BACKGROUND_ARRAY
                    if total > 0 else BACKGROUND_ARRAY)
        else:
            f[i] = BACKGROUND_ARRAY
    return f


def conservation(f: np.ndarray) -> np.ndarray:
    """Per-position Kullback-Leibler divergence from the background."""
    mask = f > 0
    ratio = np.divide(f, BACKGROUND_ARRAY[np.newaxis, :], out=np.ones_like(f, dtype=np.float64), where=mask)
    return np.sum(np.where(mask, f * np.log(ratio), 0.0), axis=1)


def _block_size(length: int, block_size: int | None) -> int:
    if block_size is not None and block_size > 0:
        return min(int(block_size), length)
    target = max(64, int(os.environ.get("SCA_BLOCK_TARGET_MB", "512"))) * 1024 ** 2
    per_position = 20 * length * 20 * np.dtype(np.float64).itemsize
    return max(1, min(length, target // max(1, per_position)))


def sca_matrix(msa: np.ndarray, weights: np.ndarray | None = None, f: np.ndarray | None = None,
               block_size: int | None = None) -> np.ndarray:
    """Position-level SCA matrix ``C_ij = ||<δφ_i^a δφ_j^b>||_F``, computed in position blocks."""
    n, length = msa.shape
    weights = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if f is None:
        f = frequencies(msa, weights)
    total = float(np.sum(weights))
    log_ratio = np.log(np.clip(f, 1e-10, None) / BACKGROUND_ARRAY)
    phi = np.zeros((n, length, 20), dtype=np.float64)
    present = msa >= 0
    s_idx, i_idx = np.where(present)
    a_idx = msa[present]
    phi[s_idx, i_idx, a_idx] = log_ratio[i_idx, a_idx]
    centered = phi - np.tensordot(weights, phi, axes=(0, 0)) / total
    step = _block_size(length, block_size)
    matrix = np.empty((length, length), dtype=np.float64)
    for start in range(0, length, step):
        stop = min(start + step, length)
        block = np.einsum("s,sia,sjb->iajb", weights, centered[:, start:stop, :], centered,
                          optimize=True) / total
        matrix[start:stop] = np.sqrt(np.sum(block ** 2, axis=(1, 3)))
    return matrix


def _shuffled_eigenvalues(msa, weights, seed, block_size):
    rng = np.random.default_rng(seed)
    shuffled = msa.copy()
    for column in range(shuffled.shape[1]):
        rng.shuffle(shuffled[:, column])
    return np.sort(np.linalg.eigvalsh(sca_matrix(shuffled, weights, block_size=block_size)))[::-1]


_WORKER: dict = {}


def _init_worker(msa, weights, block_size):
    _WORKER.update(msa=msa, weights=weights, block_size=block_size)


def _worker(seed):
    return _shuffled_eigenvalues(_WORKER["msa"], _WORKER["weights"], seed, _WORKER["block_size"])


def significant_modes(matrix: np.ndarray, msa: np.ndarray, weights: np.ndarray, *,
                      n_random: int = 100, threshold: float = 2.0, max_sectors: int = 10,
                      use_ica: bool = True, random_seed: int | None = None,
                      workers: int = 1, block_size: int | None = None) -> dict:
    """Significant eigenvectors (ICA-rotated) and their sectors.

    A mode is significant when its eigenvalue exceeds the mean + ``threshold`` SD
    of the same-rank eigenvalue over ``n_random`` column-shuffled alignments
    (at least 1, at most ``max_sectors``). Each returned vector has unit norm.
    """
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    if msa is not None and n_random > 0:
        seeds = [int(child.generate_state(1, dtype=np.uint64)[0])
                 for child in np.random.SeedSequence(random_seed).spawn(n_random)]
        workers = max(1, min(workers or os.cpu_count() or 1, n_random))
        if workers == 1:
            random_values = [_shuffled_eigenvalues(msa, weights, s, block_size) for s in seeds]
        else:
            import multiprocessing as mp
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=(msa, weights, block_size),
                                     mp_context=mp.get_context("fork")) as pool:
                random_values = list(pool.map(_worker, seeds))
        random_values = np.array(random_values)
        cutoff = np.mean(random_values, axis=0) + threshold * np.std(random_values, axis=0)
        n_sig = int(np.sum(values[:len(cutoff)] > cutoff[:len(values)]))
        n_sig = max(1, min(n_sig, max_sectors))
    else:
        n_sig = min(5, max_sectors)
    top = vectors[:, :n_sig]
    info = {"use_ica_requested": bool(use_ica), "n_significant": n_sig, "ica_applied": False,
            "ica_converged": None, "ica_fallback_reason": None, "readout": "eigenvectors"}
    if use_ica and n_sig > 1:
        from sklearn.decomposition import FastICA
        from sklearn.exceptions import ConvergenceWarning

        ica = FastICA(n_components=n_sig, random_state=42, max_iter=1000)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                modes = ica.fit_transform(top)
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            info.update(ica_applied=True, ica_converged=converged, readout="ica_components")
            if not converged:
                info["ica_fallback_reason"] = "FastICA did not converge in 1000 iterations; components used"
        except Exception as exc:  # noqa: BLE001 - recorded fallback to the eigenvectors
            info["ica_fallback_reason"] = f"{type(exc).__name__}: {exc}"
            modes = top
    else:
        modes = top
        if use_ica:
            info["ica_fallback_reason"] = f"n_significant={n_sig} <= 1; ICA not applicable"
    for k in range(modes.shape[1]):
        norm = np.linalg.norm(modes[:, k])
        if norm > 0:
            modes[:, k] /= norm
    sectors = []
    for k in range(modes.shape[1]):
        w = np.abs(modes[:, k])
        sectors.append(np.where(w > np.mean(w) + 1.5 * np.std(w))[0])
    return {"vectors": modes, "eigenvalues": values, "n_significant": n_sig,
            "sectors": sectors, "readout_info": info}


def run(name: str, reference: str, msa_path: Path, output_dir: Path, *, msa_format: str = "auto",
        n_random: int = 100, max_sectors: int = 10, random_seed: int | None = None,
        workers: int = 1, block_size: int | None = None, filtered_dir: Path | None = None) -> dict:
    """Filter the alignment against ``reference``, run SCA and write the ``sca`` bundle.

    The filtered sequence and position map are also written to ``filtered_dir``
    (default: ``output_dir``) for the single-sequence methods.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filtered = filtered_alignment(reference, msa_path, msa_format)
    save_filtered(filtered, filtered_dir or output_dir, name)
    (output_dir / "sequence.txt").write_text(filtered.sequence)
    msa = filtered.msa
    weights, n_eff = sequence_weights(msa)
    f = frequencies(msa, weights)
    matrix = sca_matrix(msa, weights, f, block_size=block_size)
    result = significant_modes(matrix, msa, weights, n_random=n_random, max_sectors=max_sectors,
                               random_seed=random_seed, workers=workers, block_size=block_size)
    bundle = {"matrix": matrix, "eigenvectors": result["vectors"], "eigenvalues": result["eigenvalues"],
              "n_significant": result["n_significant"], "msa_matrix": msa, "weights": weights,
              "sequence": filtered.sequence, "position_map": filtered.position_map,
              "readout_info": result["readout_info"], "canonical_sequence": reference}
    np.save(output_dir / "sca_data.npy", bundle)
    metadata = {"protein": name, "sequence_length": len(filtered.sequence),
                "timestamp": datetime.now().isoformat(), "msa_file": str(msa_path),
                "n_sequences": int(msa.shape[0]), "n_positions": int(msa.shape[1]),
                "n_effective_sequences": n_eff, "n_significant_modes": result["n_significant"],
                "readout_info": result["readout_info"], "conservation": conservation(f).tolist(),
                "sector_sizes": [len(s) for s in result["sectors"]], "n_random": n_random}
    (output_dir / "results.json").write_text(json.dumps(metadata, indent=2))
    return metadata

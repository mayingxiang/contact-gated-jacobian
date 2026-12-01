"""Sector read-out: average-product correction, eigendecomposition and loading threshold.

The read-out used for the contact-gated Jacobian and all eigenvector-based
comparators is:

1. average-product correction (APC) of the coupling matrix,
2. eigendecomposition of the corrected matrix,
3. the leading ``n_sectors`` eigenvectors (default 5),
4. for each eigenvector, the residues whose absolute loading exceeds the mean
   absolute loading by more than ``threshold_std`` standard deviations (default 1.5).
"""

from __future__ import annotations

import numpy as np

N_SECTORS = 5
THRESHOLD_STD = 1.5


def apc(matrix: np.ndarray, *, zero_input_diagonal: bool = False) -> np.ndarray:
    """Average-product correction ``C_ij - C_i. * C_.j / C_..`` with a zeroed output diagonal.

    ``zero_input_diagonal=True`` sets self-couplings to zero before the row,
    column and global means are formed. The reported ESM-C results use this
    convention for both the ungated and the gated coupling.
    """
    working = np.asarray(matrix, dtype=np.float64).copy()
    if zero_input_diagonal:
        np.fill_diagonal(working, 0.0)
    row_means = working.mean(axis=1, keepdims=True)
    col_means = working.mean(axis=0, keepdims=True)
    global_mean = working.mean()
    corrected = working - (row_means @ col_means) / global_mean
    np.fill_diagonal(corrected, 0)
    return corrected


def eigenmodes(matrix: np.ndarray, n_modes: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvectors and eigenvalues of a symmetric matrix, sorted by decreasing eigenvalue.

    ``numpy.linalg.eigh`` reads the lower triangle. Returns ``(vectors[L, k], values[k])``.
    """
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    if n_modes is not None:
        values, vectors = values[:n_modes], vectors[:, :n_modes]
    return vectors, values


def ica_modes(eigenvectors: np.ndarray, n_modes: int, random_state: int = 42) -> np.ndarray:
    """FastICA rotation of the leading eigenvectors (used only by the SCA comparator path).

    Each component is scaled to unit norm. If ICA fails the eigenvectors are returned.
    """
    from sklearn.decomposition import FastICA

    ica = FastICA(n_components=n_modes, random_state=random_state, max_iter=1000)
    try:
        modes = ica.fit_transform(eigenvectors)
        for k in range(modes.shape[1]):
            norm = np.linalg.norm(modes[:, k])
            if norm > 0:
                modes[:, k] /= norm
        return modes
    except Exception:  # noqa: BLE001 - documented fallback to the unrotated vectors
        return eigenvectors


def extract_sectors(
    eigenvectors: np.ndarray,
    n_sectors: int | None = None,
    threshold_std: float = THRESHOLD_STD,
) -> list[np.ndarray]:
    """Residue indices of each sector: ``|v_k| > mean(|v_k|) + threshold_std * std(|v_k|)``.

    Uses ``min(n_sectors, available columns)`` eigenvectors.
    """
    _, k = eigenvectors.shape
    n = k if n_sectors is None else min(n_sectors, k)
    sectors = []
    for column in range(n):
        weights = np.abs(eigenvectors[:, column])
        cutoff = np.mean(weights) + threshold_std * np.std(weights)
        sectors.append(np.where(weights > cutoff)[0])
    return sectors


def sector_union(sectors: list[np.ndarray]) -> np.ndarray:
    """Sorted unique union of sector residue indices."""
    if not sectors:
        return np.array([], dtype=np.int64)
    return np.unique(np.concatenate([np.asarray(s, dtype=np.int64) for s in sectors]))


def adjacency_modes(adjacency: np.ndarray, n_modes: int) -> np.ndarray:
    """Leading eigenvectors of a symmetrized, zero-diagonal adjacency matrix."""
    a = np.asarray(adjacency, dtype=np.float64)
    a = (a + a.T) / 2.0
    np.fill_diagonal(a, 0.0)
    values, vectors = np.linalg.eigh(a)
    order = np.argsort(values)[::-1]
    return vectors[:, order[:n_modes]]


def laplacian_modes(adjacency: np.ndarray, n_modes: int) -> np.ndarray:
    """Smallest non-trivial eigenvectors of the normalized graph Laplacian."""
    a = np.asarray(adjacency, dtype=np.float64)
    a = (a + a.T) / 2.0
    np.fill_diagonal(a, 0.0)
    degree = a.sum(axis=1)
    with np.errstate(divide="ignore"):
        d_inv = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0)
    lap = np.eye(a.shape[0]) - (d_inv[:, None] * a * d_inv[None, :])
    lap = (lap + lap.T) / 2.0
    values, vectors = np.linalg.eigh(lap)
    order = np.argsort(values)
    return vectors[:, order[1:1 + n_modes]]

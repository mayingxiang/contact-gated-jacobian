"""Alignment-derived comparator couplings: conservation, mutual information and mean-field Potts.

All take an integer-encoded alignment ``msa[N, L]`` (amino acids 0-19, gap -1)
and sequence weights ``[N]``.
"""

from __future__ import annotations

import numpy as np

from ..models.sca import conservation, frequencies

MI_PSEUDOCOUNT = 0.5
DCA_PSEUDOCOUNT = 0.2


def conservation_coupling(msa: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Outer product of per-position KL conservation, zero diagonal."""
    d = conservation(frequencies(msa, weights))
    coupling = np.outer(d, d).astype(np.float64)
    np.fill_diagonal(coupling, 0.0)
    return coupling


def mutual_information(msa: np.ndarray, weights: np.ndarray, n_aa: int = 20,
                       pseudocount: float = MI_PSEUDOCOUNT) -> np.ndarray:
    """Pairwise mutual information with a uniform pseudocount, zero diagonal, no APC."""
    msa = np.asarray(msa)
    w = np.asarray(weights, dtype=np.float64)
    n, length = msa.shape
    a = n_aa
    m_eff = float(w.sum())
    if m_eff <= 0:
        raise ValueError("non-positive effective sequence weight")
    onehot = np.zeros((n, length, a), dtype=np.float64)
    rows, cols = np.nonzero(msa >= 0)
    onehot[rows, cols, msa[rows, cols]] = 1.0
    weighted = onehot * w[:, None, None]
    fij = ((weighted.reshape(n, length * a).T @ onehot.reshape(n, length * a)) / m_eff).reshape(length, a, length, a)
    fi = weighted.sum(axis=0) / m_eff
    fij = (1 - pseudocount) * fij + pseudocount / (a * a)
    fi = (1 - pseudocount) * fi + pseudocount / a
    fi_outer = fi[:, :, None, None] * fi[None, None, :, :]
    fij_t = np.transpose(fij, (0, 2, 1, 3))
    fio_t = np.transpose(fi_outer, (0, 2, 1, 3))
    mi = np.sum(fij_t * np.log(fij_t / fio_t), axis=(2, 3))
    np.fill_diagonal(mi, 0.0)
    return mi


def mutual_information_apc(msa: np.ndarray, weights: np.ndarray, n_aa: int = 20,
                           pseudocount: float = MI_PSEUDOCOUNT) -> np.ndarray:
    """Mutual information with its own average-product correction (the coevolution axis)."""
    mi = mutual_information(msa, weights, n_aa, pseudocount)
    mean_i = mi.mean(axis=1, keepdims=True)
    mean_all = mi.mean()
    correction = (mean_i @ mean_i.T) / mean_all if mean_all > 0 else np.zeros_like(mi)
    out = mi - correction
    np.fill_diagonal(out, 0.0)
    return out


def mean_field_dca(msa: np.ndarray, weights: np.ndarray, n_states: int = 21,
                   pseudocount: float = DCA_PSEUDOCOUNT) -> np.ndarray:
    """Mean-field Potts couplings (Morcos et al. 2011): Frobenius norm of zero-sum-gauged blocks.

    Gaps are the 21st state. Returns the raw [L, L] norm with a zero diagonal;
    APC is applied later in the common read-out.
    """
    msa = np.asarray(msa)
    n, length = msa.shape
    q = int(n_states)
    qr = q - 1
    w = np.asarray(weights, dtype=np.float64)
    m_eff = float(w.sum())
    if m_eff <= 0:
        raise ValueError("non-positive effective sequence weight")
    code = np.clip(np.where(msa < 0, q - 1, msa), 0, q - 1).astype(np.int64)
    onehot = np.zeros((n, length, q), dtype=np.float64)
    onehot[np.arange(n)[:, None], np.arange(length)[None, :], code] = 1.0
    weighted = onehot * w[:, None, None]
    fi = weighted.sum(axis=0) / m_eff
    fij = ((weighted.reshape(n, length * q).T @ onehot.reshape(n, length * q)) / m_eff).reshape(length, q, length, q)
    fi = (1.0 - pseudocount) * fi + pseudocount / q
    fij = (1.0 - pseudocount) * fij + pseudocount / (q * q)
    fir = fi[:, :qr]
    cov = fij[:, :qr, :, :qr] - fir[:, :, None, None] * fir[None, None, :, :]
    for i in range(length):
        cov[i, :, i, :] = np.diag(fir[i]) - np.outer(fir[i], fir[i])
    e = (-np.linalg.inv(cov.reshape(length * qr, length * qr))).reshape(length, qr, length, qr)
    blocks = np.transpose(e, (0, 2, 1, 3))
    blocks = (blocks - blocks.mean(axis=2, keepdims=True) - blocks.mean(axis=3, keepdims=True)
              + blocks.mean(axis=(2, 3), keepdims=True))
    norm = np.sqrt(np.sum(blocks * blocks, axis=(2, 3)))
    np.fill_diagonal(norm, 0.0)
    return norm

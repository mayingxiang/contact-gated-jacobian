"""The contact gate ``J_gated = J ⊙ (1 + α C)`` and its controls."""

from __future__ import annotations

import numpy as np

ALPHA = 5.0
MIN_COVERAGE = 0.5  # at least half of the coupling rows must map to the contact graph


def alpha_tag(alpha: float) -> str:
    """Method-name-safe tag: 5.0 -> '5', 0.5 -> '0p5'."""
    return f"{alpha:g}".replace(".", "p")


def contacts_in_coupling_space(coupling_map: np.ndarray, contacts: np.ndarray,
                               contacts_map: np.ndarray) -> tuple[np.ndarray, float]:
    """Re-index a contact map onto the rows of a coupling matrix through canonical positions.

    ``coupling_map`` and ``contacts_map`` are row -> canonical position arrays for
    the coupling and the contact map. Rows without a match get no contacts.
    Returns ``(C [L, L] float64, fraction of coupling rows matched)``.
    """
    contacts = np.asarray(contacts, dtype=np.float64)
    length = len(coupling_map)
    canonical_to_row = {int(contacts_map[r]): r for r in range(len(contacts_map))}
    index = np.array([canonical_to_row.get(int(coupling_map[i]), -1) for i in range(length)],
                     dtype=np.int64)
    valid = np.where(index >= 0)[0]
    out = np.zeros((length, length), dtype=np.float64)
    if valid.size:
        rows = index[valid]
        out[np.ix_(valid, valid)] = contacts[np.ix_(rows, rows)]
    return out, float(valid.size / max(length, 1))


def soft_gate(coupling: np.ndarray, contacts: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """``J ⊙ (1 + α C)``."""
    return coupling * (1.0 + float(alpha) * contacts)


def hard_mask(coupling: np.ndarray, contacts: np.ndarray) -> np.ndarray:
    """``J ⊙ C``."""
    return coupling * contacts


def shuffled_contacts(contacts: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Random symmetric contact map with the same number of off-diagonal contacts."""
    length = contacts.shape[0]
    upper = np.triu_indices(length, k=1)
    n_edges = int((contacts[upper] > 0).sum())
    out = np.zeros_like(contacts)
    if n_edges > 0 and upper[0].size > 0:
        pick = rng.choice(upper[0].size, size=min(n_edges, upper[0].size), replace=False)
        out[upper[0][pick], upper[1][pick]] = 1.0
        out = out + out.T
    return out

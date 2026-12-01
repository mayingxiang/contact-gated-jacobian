"""Deterministic random streams for null distributions.

A null drawn for one scoring unit (for example one protein, method and sector)
uses a seed derived from the identity of that unit, so the draw does not depend
on which other proteins or methods are scored in the same run.
"""

from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["seed_for", "rng_for"]

_DIGEST_BYTES = 4  # numpy RandomState accepts seeds in [0, 2**32)


def seed_for(seed: int, *parts: object) -> int:
    """Return a stable 32-bit seed for ``seed`` and the parts naming a scoring unit.

    blake2b is used instead of ``hash()`` because Python string hashing is salted
    per process.
    """
    key = "|".join([str(seed), *(str(p) for p in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=_DIGEST_BYTES).digest(), "big")


def rng_for(seed: int, *parts: object) -> np.random.RandomState:
    """``RandomState`` seeded by :func:`seed_for`."""
    return np.random.RandomState(seed_for(seed, *parts))

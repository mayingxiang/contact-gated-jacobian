"""Sparse-autoencoder (SAE) feature comparator on ESM-C layer-24 representations.

A top-k SAE (k = 32 active features, 8 x 1152 = 9,216 features) is trained for
300 epochs (Adam, learning rate 1e-3, batch 4096, ``torch.manual_seed(0)``) on
the standardized layer-24 residue representations pooled over all benchmark
proteins of length <= 1024. For each protein, features firing on 4 residues to
50 % of the protein are ranked by total activation and up to eight define
sectors (the residues where the feature is active).

The training set overlaps the evaluated proteins, so this is an unsupervised
comparator. GPU training is not guaranteed to be bitwise reproducible; the
trained weights are written next to the bundles (``sae.pt``).

Three other feature-selection rules (Methods 4.6) are applied to the same trained
SAE by :func:`rule_sectors`: features firing on 3 to 18 residues ranked by total
activation, with their firing residues as the sector (``esmc_sae_specific``), and
features firing on at least two residues ranked by peak activation
(``esmc_sae_peak``) or by peak-to-total activation (``esmc_sae_conc``), each
defining a sector of its ten most active residues.
"""

from __future__ import annotations

import numpy as np

LAYER = 24
EXPANSION = 8
K = 32
EPOCHS = 300
BATCH = 4096
LR = 1e-3
N_SECTORS = 8
MIN_SIZE = 4
MAX_FRACTION = 0.5
MAX_LENGTH = 1024

SELECTION_RULES = {
    "esmc_sae_specific": dict(strategy="specific", sector_size=0, min_size=3, max_size=18),
    "esmc_sae_peak": dict(strategy="peak", sector_size=10, min_size=3, max_size=18),
    "esmc_sae_conc": dict(strategy="conc", sector_size=10, min_size=3, max_size=18),
}


def _torch():
    import torch

    return torch


def make_sae(d_model: int, n_features: int, k: int):
    torch = _torch()

    class TopKSAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.k = int(k)
            self.b_dec = torch.nn.Parameter(torch.zeros(d_model))
            w = torch.randn(d_model, n_features)
            w = w / w.norm(dim=0, keepdim=True).clamp_min(1e-8)
            self.W_dec = torch.nn.Parameter(w)
            self.W_enc = torch.nn.Parameter(w.t().clone())
            self.b_enc = torch.nn.Parameter(torch.zeros(n_features))

        def encode(self, x):
            z = torch.relu((x - self.b_dec) @ self.W_enc.t() + self.b_enc)
            values, index = z.topk(self.k, dim=-1)
            return torch.zeros_like(z).scatter(-1, index, values)

        def forward(self, x):
            z = self.encode(x)
            return z @ self.W_dec.t() + self.b_dec, z

        @torch.no_grad()
        def normalize_decoder(self):
            self.W_dec.data = self.W_dec.data / self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-8)

    return TopKSAE()


def train(x: np.ndarray, n_features: int, k: int = K, epochs: int = EPOCHS, batch: int = BATCH,
          lr: float = LR, device: str = "cuda", seed: int = 0):
    """Train on standardized representations ``x[N, D]``; returns ``(sae, final statistics)``."""
    torch = _torch()
    torch.manual_seed(seed)
    sae = make_sae(x.shape[1], n_features, k).to(device)
    data = torch.tensor(x, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    total_variance = float(data.var(dim=0).sum().item())
    stats = {}
    for epoch in range(epochs):
        order = torch.randperm(data.shape[0], device=device)
        for i in range(0, data.shape[0], batch):
            xb = data[order[i:i + batch]]
            reconstruction, _ = sae(xb)
            loss = ((reconstruction - xb) ** 2).sum(dim=-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sae.normalize_decoder()
        if epoch % 25 == 0 or epoch == epochs - 1:
            with torch.no_grad():
                reconstruction, z = sae(data)
                mse = float(((reconstruction - data) ** 2).sum(dim=-1).mean().item())
            stats = {"epoch": epoch, "mse": mse, "frac_var_explained": 1.0 - mse / (total_variance + 1e-8),
                     "alive_features": int((z > 0).any(dim=0).sum().item()), "n_features": n_features}
    return sae, stats


def layer_representation(model, sequence: str, layer: int = LAYER, device: str = "cuda") -> np.ndarray:
    torch = _torch()
    tokens = torch.tensor([model.tokenizer.encode(sequence)], device=device, dtype=torch.long)
    with torch.inference_mode():
        hidden = model.forward(sequence_tokens=tokens).hidden_states
    return hidden[layer][0, 1:len(sequence) + 1, :].float().cpu().numpy()


def load(path, device: str = "cuda"):
    """A trained SAE and its standardization from ``sae.pt``: ``(sae, mean, std, layer)``."""
    torch = _torch()
    checkpoint = torch.load(path, map_location=device, weights_only=False)  # holds numpy mean/std
    if "k" not in checkpoint:
        raise KeyError(f"{path} does not record the number of active features 'k'")
    d_model, n_features = checkpoint["state_dict"]["W_dec"].shape
    sae = make_sae(int(d_model), int(n_features), int(checkpoint["k"])).to(device)
    sae.load_state_dict(checkpoint["state_dict"])
    sae.eval()
    return (sae, np.asarray(checkpoint["mean"], dtype=np.float32), np.asarray(checkpoint["std"], dtype=np.float32),
            int(checkpoint.get("layer", LAYER)))


def encode(sae, x: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Top-k sparse feature activations ``z[L, F]`` of standardized representations ``x[L, D]``."""
    torch = _torch()
    with torch.no_grad():
        return sae.encode(torch.tensor(x, dtype=torch.float32, device=device)).cpu().numpy()


def feature_sectors(sae, x: np.ndarray, device: str = "cuda", n_sectors: int = N_SECTORS,
                    min_size: int = MIN_SIZE, max_fraction: float = MAX_FRACTION,
                    threshold: float = 0.0) -> tuple[list[np.ndarray], list[int]]:
    z = encode(sae, x, device)
    length = z.shape[0]
    support = (z > threshold).sum(axis=0)
    mass = z.sum(axis=0)
    max_size = max(min_size, int(np.floor(max_fraction * length)))
    candidates = [f for f in range(z.shape[1]) if min_size <= support[f] <= max_size]
    candidates.sort(key=lambda f: mass[f], reverse=True)
    chosen = candidates[:n_sectors]
    return [np.nonzero(z[:, f] > threshold)[0].astype(np.int64) for f in chosen], [int(f) for f in chosen]


def rule_sectors(z: np.ndarray, strategy: str, n_sectors: int = N_SECTORS, sector_size: int = 10,
                 min_size: int = 3, max_size: int = 18) -> tuple[list[np.ndarray], list[int]]:
    """Sectors of one exploratory selection rule from feature activations ``z[L, F]``.

    Returns the sectors with at least two residues and the ids of all chosen features.
    """
    support = (z > 0).sum(axis=0)
    mass = z.sum(axis=0)
    peak = z.max(axis=0)
    if strategy == "specific":
        candidates = [f for f in range(z.shape[1]) if min_size <= support[f] <= max_size]
        candidates.sort(key=lambda f: mass[f], reverse=True)
        chosen = candidates[:n_sectors]
        sectors = [np.nonzero(z[:, f] > 0)[0].astype(np.int64) for f in chosen]
    elif strategy in ("peak", "conc"):
        score = peak if strategy == "peak" else peak / (mass + 1e-9)
        candidates = [f for f in range(z.shape[1]) if support[f] >= 2]
        candidates.sort(key=lambda f: score[f], reverse=True)
        chosen = candidates[:n_sectors]
        sectors = []
        for f in chosen:
            order = np.argsort(z[:, f])[::-1][:sector_size]
            sectors.append(order[z[order, f] > 0].astype(np.int64))
    else:
        raise ValueError(f"unknown selection strategy {strategy!r}")
    return [s for s in sectors if len(s) >= 2], [int(f) for f in chosen]

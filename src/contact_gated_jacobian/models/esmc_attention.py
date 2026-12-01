"""ESM-C attention comparator.

Attention weights are recomputed from the query and key tensors passed to
``torch.nn.functional.scaled_dot_product_attention`` during one forward pass,
averaged over heads and over all 36 layers, restricted to residue tokens,
symmetrized and given a zero diagonal.
"""

from __future__ import annotations

import numpy as np


def attention_coupling(model, sequence: str, device: str = "cuda") -> tuple[np.ndarray, int]:
    """Mean-over-heads, mean-over-layers symmetric attention map [L, L] and the layer count."""
    import torch
    import torch.nn.functional as F

    length = len(sequence)
    tokens = torch.tensor([model.tokenizer.encode(sequence)], device=device, dtype=torch.long)
    n_tokens = int(tokens.shape[1])
    state = {"sum": torch.zeros(n_tokens, n_tokens, dtype=torch.float32, device=device), "n": 0}
    original = F.scaled_dot_product_attention

    def capture(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        out = original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                       is_causal=is_causal, scale=scale, **kw)
        s = scale if scale is not None else 1.0 / (query.shape[-1] ** 0.5)
        scores = torch.matmul(query.float(), key.float().transpose(-2, -1)) * s
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            scores = scores + attn_mask
        elif attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        if weights.shape[-1] == n_tokens:
            state["sum"] += weights[0].mean(dim=0)
            state["n"] += 1
        return out

    F.scaled_dot_product_attention = capture
    try:
        with torch.inference_mode():
            model.forward(sequence_tokens=tokens)
    finally:
        F.scaled_dot_product_attention = original
    if state["n"] == 0:
        raise RuntimeError("no attention layers were captured")
    attention = (state["sum"] / state["n"]).detach().cpu().numpy()[1:length + 1, 1:length + 1]
    attention = 0.5 * (attention + attention.T)
    np.fill_diagonal(attention, 0.0)
    return attention.astype(np.float64), state["n"]

"""Simulated weight-only quantisation ("fake quant") to measure quality loss before export.

Mimics llama.cpp's simple block formats: symmetric round-to-nearest with one scale per block of
32 weights along the input dimension.
- Q8_0: 8-bit, scale = max|w| / 127   → 8.5 bits/weight incl. fp16 scale
- Q4_0: 4-bit, scale = max|w| / 7 (values −8..7) → 4.5 bits/weight incl. fp16 scale

Weights are quantised then dequantised in place, so the model runs unchanged in PyTorch and the
measured accuracy is what the quantised file would give (up to kernel rounding differences).
Norm weights and biases (1-D tensors) stay in full precision, as llama.cpp does.
"""

from __future__ import annotations

import torch

FORMATS = {"q8_0": (8, 127), "q4_0": (4, 7)}
BLOCK = 32


def fake_quant(w: torch.Tensor, fmt: str, block: int = BLOCK) -> torch.Tensor:
    bits, qmax = FORMATS[fmt]
    rows, cols = w.shape
    if cols % block:
        raise ValueError(f"input dim {cols} not divisible by block {block}")
    x = w.float().reshape(rows, cols // block, block)
    scale = x.abs().amax(dim=-1, keepdim=True) / qmax
    scale = scale.to(torch.float16).float().clamp(min=1e-12)          # stored as fp16
    q = torch.clamp(torch.round(x / scale), -qmax - (1 if bits == 4 else 0), qmax)
    return (q * scale).reshape(rows, cols).to(w.dtype)


@torch.no_grad()
def quantize_model_(model, fmt: str) -> dict:
    """Fake-quantise every 2-D weight in place (embedding / tied head included). Returns stats."""
    n_q = n_kept = 0
    seen = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() == 2 and p.shape[1] % BLOCK == 0:
            p.copy_(fake_quant(p.data, fmt))
            n_q += p.numel()
        else:
            n_kept += p.numel()
    bits = FORMATS[fmt][0] + 16 / BLOCK
    return {"format": fmt, "quantized_params": n_q, "full_precision_params": n_kept,
            "est_file_gb": round((n_q * bits / 8 + n_kept * 2) / 1e9, 3)}

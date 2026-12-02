"""Weight-space model merging (DECISIONS D-014).

All methods work tensor by tensor, so peak RAM is a few tensors, not whole models.
Inputs must share one base model (same architecture, shapes and tokenizer; CONSTRAINTS M7).

Methods (b = base weights, m_i = ingredient i, tau_i = m_i - b = "task vector"):

- ``linear``          sum_i w_i m_i                          (model soup; weights normalised)
- ``slerp``           spherical interpolation of exactly two models at t
- ``task_arithmetic`` b + lambda * sum_i w_i tau_i            (Ilharco et al. 2022)
- ``ties``            b + lambda * disjoint-mean(trim(tau_i), elected sign)   (Yadav et al. 2023)
- ``dare_ties``       TIES after DARE random drop + 1/(1-p) rescale       (Yu et al. 2023)

Arithmetic is done in float32 and cast back to the base dtype.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import save_file

METHODS = ("linear", "slerp", "task_arithmetic", "ties", "dare_ties")
SIDE_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "LICENSE")


@dataclass
class MergeSpec:
    method: str
    models: list[str]                      # ingredient directories
    weights: list[float] | None = None     # per-ingredient weights (default: equal)
    base: str | None = None                # required for task_arithmetic / ties / dare_ties
    scale: float = 1.0                     # lambda for task-vector methods
    density: float = 1.0                   # fraction of task-vector entries kept (ties/dare)
    t: float = 0.5                         # slerp position (0 -> models[0], 1 -> models[1])
    seed: int = 0                          # dare randomness
    side_files_from: str | None = None     # tokenizer/config/chat template source (default models[0])
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method}; choose from {METHODS}")
        if not self.models:
            raise ValueError("need at least one ingredient")
        if self.weights is not None and len(self.weights) != len(self.models):
            raise ValueError("weights must match models")
        if self.method == "slerp" and len(self.models) != 2:
            raise ValueError("slerp needs exactly two models")
        if self.method in ("task_arithmetic", "ties", "dare_ties") and not self.base:
            raise ValueError(f"{self.method} needs a base model")
        if not 0.0 < self.density <= 1.0:
            raise ValueError("density must be in (0, 1]")


# ------------------------------------------------------------------ tensor-level methods


def linear(tensors: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    total = sum(weights)
    return sum(w / total * t for w, t in zip(weights, tensors))


def slerp_coeffs(a: torch.Tensor, b: torch.Tensor, t: float, eps: float = 1e-8) -> tuple[float, float]:
    """Coefficients (ca, cb) so that slerp(a, b, t) = ca*a + cb*b. Needs only norms and a dot."""
    na, nb = a.float().norm().item(), b.float().norm().item()
    dot = (a.float() * b.float()).sum().item() / ((na + eps) * (nb + eps))
    return _slerp_from_stats(na, nb, dot, t, eps)


def _slerp_from_stats(na: float, nb: float, cos: float, t: float, eps: float = 1e-8) -> tuple[float, float]:
    import math

    cos = max(-1.0, min(1.0, cos))
    if 1 - abs(cos) < 1e-6:  # nearly parallel: linear interpolation
        return 1 - t, t
    omega = math.acos(cos)
    so = math.sin(omega)
    # slerp on the unit-normalised vectors, applied to the raw tensors (norms folded in)
    return math.sin((1 - t) * omega) / so / (na + eps) * na, math.sin(t * omega) / so / (nb + eps) * nb


def slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    ca, cb = slerp_coeffs(a, b, t)
    return ca * a + cb * b


EXACT_TRIM_MAX = 1 << 24  # above this many entries, estimate thresholds from a sample
SAMPLE_SIZE = 1 << 22


def trim_threshold(tau_magnitudes: torch.Tensor, density: float) -> float:
    """Magnitude above which the top-`density` fraction of entries lies."""
    mags = tau_magnitudes.flatten().float()
    k = max(1, int(round(density * mags.numel())))
    return mags.kthvalue(mags.numel() - k + 1).values.item()


def trim(tau: torch.Tensor, density: float, threshold: float | None = None) -> torch.Tensor:
    """Keep the top-`density` fraction of entries by magnitude, zero the rest."""
    if density >= 1.0:
        return tau
    if threshold is None:
        threshold = trim_threshold(tau.abs(), density)
    return tau * (tau.abs() >= threshold)


def dare(tau: torch.Tensor, density: float, generator: torch.Generator) -> torch.Tensor:
    """Drop each entry with prob 1-density, rescale survivors by 1/density."""
    if density >= 1.0:
        return tau
    keep = torch.rand(tau.shape, generator=generator, device=tau.device) < density
    return tau * keep / density


def ties_combine(taus: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    """Elect a sign per entry from the weighted sum, then average only agreeing, non-zero entries."""
    stacked = torch.stack([w * t for w, t in zip(weights, taus)])
    sign = torch.sign(stacked.sum(dim=0))
    agree = (torch.sign(stacked) == sign) & (stacked != 0)
    summed = (stacked * agree).sum(dim=0)
    count = agree.sum(dim=0).clamp(min=1)
    return summed / count


def merge_tensor(spec: MergeSpec, tensors: list[torch.Tensor], base: torch.Tensor | None,
                 generator: torch.Generator, thresholds: list[float] | None = None,
                 slerp_c: tuple[float, float] | None = None) -> torch.Tensor:
    """Merge one tensor (or one row-chunk of it). Tensor-global quantities (TIES thresholds,
    SLERP coefficients) are passed in when the caller works chunk by chunk."""
    weights = spec.weights or [1.0] * len(tensors)
    if spec.method == "linear":
        return linear(tensors, weights)
    if spec.method == "slerp":
        ca, cb = slerp_c or slerp_coeffs(tensors[0], tensors[1], spec.t)
        return ca * tensors[0] + cb * tensors[1]
    taus = [t - base for t in tensors]
    if spec.method == "task_arithmetic":
        return base + spec.scale * sum(w * tau for w, tau in zip(weights, taus))
    if spec.method == "ties":
        ths = thresholds or [None] * len(taus)
        taus = [trim(tau, spec.density, th) for tau, th in zip(taus, ths)]
    else:  # dare_ties
        taus = [dare(tau, spec.density, generator) for tau in taus]
    return base + spec.scale * ties_combine(taus, weights)


# ------------------------------------------------------------------ model-level driver


CHUNK_ENTRIES = 1 << 24  # merge large tensors in row chunks of ~16M entries (bounded GPU memory)


def _tensor_thresholds(spec: MergeSpec, raw: list[torch.Tensor], base: torch.Tensor | None) -> list[float] | None:
    """Per-ingredient TIES trim thresholds over the WHOLE tensor (exact, or from a fixed sample)."""
    if spec.method != "ties" or spec.density >= 1.0:
        return None
    flat_b = base.flatten()
    if flat_b.numel() > EXACT_TRIM_MAX:
        g = torch.Generator().manual_seed(spec.seed)
        idx = torch.randint(0, flat_b.numel(), (SAMPLE_SIZE,), generator=g)
    else:
        idx = None
    out = []
    for r in raw:
        flat = r.flatten()
        diff = (flat[idx].float() - flat_b[idx].float()) if idx is not None else (flat.float() - flat_b.float())
        out.append(trim_threshold(diff.abs(), spec.density))
    return out


def _tensor_slerp(spec: MergeSpec, raw: list[torch.Tensor]) -> tuple[float, float] | None:
    if spec.method != "slerp":
        return None
    a, b = raw
    na = nb = dot = 0.0
    for r0 in range(0, a.shape[0] if a.dim() else 1, 4096):
        sa = (a[r0:r0 + 4096] if a.dim() else a).float()
        sb = (b[r0:r0 + 4096] if b.dim() else b).float()
        na += (sa * sa).sum().item()
        nb += (sb * sb).sum().item()
        dot += (sa * sb).sum().item()
    na, nb = na ** 0.5, nb ** 0.5
    return _slerp_from_stats(na, nb, dot / ((na + 1e-8) * (nb + 1e-8)), spec.t)


_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class _TensorReader:
    """Reads tensors from a .safetensors file with plain seek/read instead of a memory map.

    Under Windows memory pressure (low commit limit), several concurrent safetensors mmaps
    crashed the process with an access violation; buffered reads avoid that (D-022)."""

    def __init__(self, path: Path):
        self._f = open(path, "rb")
        n = int.from_bytes(self._f.read(8), "little")
        header = json.loads(self._f.read(n))
        header.pop("__metadata__", None)
        self._header, self._base = header, 8 + n

    def keys(self):
        return self._header.keys()

    def get_tensor(self, key: str) -> torch.Tensor:
        info = self._header[key]
        start, end = info["data_offsets"]
        self._f.seek(self._base + start)
        buf = bytearray(self._f.read(end - start))
        return torch.frombuffer(buf, dtype=_DTYPES[info["dtype"]]).reshape(info["shape"])


def _open_all(paths: Iterable[str]):
    return [_TensorReader(Path(p) / "model.safetensors") for p in paths]


def merge_models(spec: MergeSpec, out_dir: str | Path, device: str | None = None) -> Path:
    """Merge spec.models into out_dir (model.safetensors + side files + merge_spec.json)."""
    spec.validate()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = _open_all(spec.models)
    base_handle = _open_all([spec.base])[0] if spec.base else None
    keys = sorted(handles[0].keys())
    for h in handles[1:] + ([base_handle] if base_handle else []):
        if sorted(h.keys()) != keys:
            raise ValueError("ingredients have different tensor names: not the same architecture")
    # Arithmetic runs on the GPU when present: the 136M-entry embedding matrix needs several
    # fp32 copies (and a kthvalue for TIES), which overflowed 15 GB system RAM on CPU.
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    generator = torch.Generator(device=device).manual_seed(spec.seed)
    merged: dict[str, torch.Tensor] = {}
    for key in keys:
        raw = [h.get_tensor(key) for h in handles]   # CPU, original dtype (bf16)
        dtype = raw[0].dtype
        if any(r.shape != raw[0].shape for r in raw):
            raise ValueError(f"shape mismatch for {key}")
        base_raw = base_handle.get_tensor(key) if base_handle else None
        thresholds = _tensor_thresholds(spec, raw, base_raw)
        slerp_c = _tensor_slerp(spec, raw)
        rows = raw[0].shape[0] if raw[0].dim() > 0 else 1
        per_row = max(1, raw[0].numel() // rows)
        step = max(1, CHUNK_ENTRIES // per_row)
        pieces = []
        for r0 in range(0, rows, step):
            sl = slice(r0, r0 + step) if raw[0].dim() > 0 else slice(None)
            ts = [r[sl].to(device).float() for r in raw]
            bt = base_raw[sl].to(device).float() if base_raw is not None else None
            pieces.append(merge_tensor(spec, ts, bt, generator, thresholds, slerp_c).to(dtype).cpu())
            del ts, bt
        merged[key] = (torch.cat(pieces) if raw[0].dim() > 0 else pieces[0]).contiguous()
        del raw, base_raw, pieces
    save_file(merged, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    src = Path(spec.side_files_from or spec.models[0])
    for name in SIDE_FILES:
        if (src / name).exists():
            shutil.copyfile(src / name, out_dir / name)
    (out_dir / "merge_spec.json").write_text(json.dumps(spec.__dict__, indent=2), encoding="utf-8")
    return out_dir

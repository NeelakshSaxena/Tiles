"""Short GPU measurements (a few minutes total): matmul TFLOPS, generation speed, and peak
memory of one full-parameter training step of a local model.

Usage:  python scripts/bench_gpu.py --model models/Qwen__Qwen2.5-0.5B --out logs/bench_gpu.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def matmul_tflops(n: int = 8192, dtype=torch.bfloat16, seconds: float = 20.0) -> dict:
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    iters, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds:
        a @ b
        iters += 1
        if iters % 10 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del a, b
    torch.cuda.empty_cache()
    return {"n": n, "dtype": str(dtype), "seconds": round(elapsed, 1),
            "tflops": round(2 * n**3 * iters / elapsed / 1e12, 1)}


def generation_speed(model, tok, new_tokens: int = 256) -> dict:
    prompt = tok("Explain how a hash map works.", return_tensors="pt").to("cuda")
    model.generate(**prompt, max_new_tokens=8, do_sample=False)  # warm-up
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = model.generate(**prompt, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    generated = out.shape[1] - prompt["input_ids"].shape[1]
    return {"batch": 1, "new_tokens": generated, "tokens_per_s": round(generated / elapsed, 1)}


def train_step_memory(model, seq_len: int, batch: int, checkpointing: bool) -> dict:
    """One forward/backward/AdamW step in bf16 weights; reports peak memory. Restores nothing:
    call on a throwaway model copy."""
    if checkpointing:
        model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)
    x = torch.randint(0, model.config.vocab_size, (batch, seq_len), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ok, err = True, None
    except torch.cuda.OutOfMemoryError as e:
        ok, err = False, str(e).splitlines()[0]
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**30
    del opt
    torch.cuda.empty_cache()
    return {"seq_len": seq_len, "batch": batch, "checkpointing": checkpointing, "fits": ok,
            "peak_gib": round(peak, 2), "step_seconds": round(elapsed, 2), "error": err}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    result = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "total_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)}

    result["matmul_bf16"] = matmul_tflops()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.eval()
    with torch.no_grad():
        result["generation_bf16"] = generation_speed(model, tok)
    result["train_step"] = []
    for seq_len, batch, ckpt in [(1024, 1, False), (1024, 4, True), (2048, 4, True)]:
        result["train_step"].append(train_step_memory(model, seq_len, batch, ckpt))
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Full-parameter SFT of a local model from a TOML config (see configs/sft/*.toml).

Usage:  python scripts/sft.py configs/sft/<name>.toml
Output: models/sft/<experiment.name>/ (weights + tokenizer + sft_config.json), run dir in experiments/.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tiles.config import load_config
from tiles.eval.tasks import EVAL_DIR, _read_jsonl, _read_parquet
from tiles.run import create_run, log_metrics, setup_logging, write_checkpoint_metadata
from tiles.seeding import derive_seed, set_seed
from tiles.sft import (batches, encode_chat, epoch_order, gsm8k_examples, hermes_examples, lr_factor,
                       sequence_loss)

ROOT = Path(__file__).resolve().parent.parent
SFT_DIR = ROOT / "data" / "raw" / "sft"


def build_dataset(cfg: dict, tok, logger) -> list[tuple[list[int], list[int]]]:
    d = cfg["data"]
    rng_seed = derive_seed(cfg["experiment"]["seed"], "data")
    bfcl_questions = {
        "\n".join(m["content"] for m in q["question"][0] if m["role"] == "user").strip().lower()
        for q in _read_jsonl(EVAL_DIR / "bfcl_simple" / "BFCL_v3_simple.json")
    }
    chats = []
    if d.get("gsm8k", 0):
        rows = _read_parquet(SFT_DIR / "gsm8k_train" / "main" / "train-00000-of-00001.parquet")
        ex = gsm8k_examples(rows)
        chats += ex[: d["gsm8k"]] if d["gsm8k"] > 0 else ex
        logger.info("gsm8k train examples: %d", min(len(ex), d["gsm8k"]) if d["gsm8k"] > 0 else len(ex))
    if d.get("math_selfgen"):
        path = ROOT / d["math_selfgen"]
        ex = [[{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["solution"]}]
              for r in _read_jsonl(path)]
        chats += ex
        logger.info("self-generated verified math examples: %d (%s)", len(ex), d["math_selfgen"])
    if d.get("tools", 0):
        recs = []
        for f in ("func-calling-singleturn.json", "glaive-function-calling-5k.json"):
            recs += json.loads((SFT_DIR / "hermes_fc_v1" / f).read_text(encoding="utf-8"))
        ex = hermes_examples(recs, banned_questions=bfcl_questions)
        chats += ex[: d["tools"]] if d["tools"] > 0 else ex
        logger.info("tool-call examples: %d (BFCL test questions excluded)", len(ex))
    encoded = [e for e in (encode_chat(tok, c, d["max_len"]) for c in chats) if e is not None]
    logger.info("encoded %d / %d examples (max_len=%d), %d trainable tokens", len(encoded), len(chats),
                d["max_len"], sum(sum(1 for y in lab if y != -100) for _, lab in encoded))
    import random
    random.Random(rng_seed).shuffle(encoded)
    return encoded


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    run_dir, meta = create_run(config_path)
    logger = setup_logging(run_dir)
    seed = cfg["experiment"]["seed"]
    set_seed(seed)
    t = cfg["train"]
    out_dir = ROOT / "models" / "sft" / cfg["experiment"]["name"]

    tok = AutoTokenizer.from_pretrained(t["init"])
    # Load bf16 straight onto the GPU, then upcast only the trainable weights to fp32 (master
    # weights). The frozen tied embedding stays bf16. Keeps host RAM / Windows commit charge low:
    # on WDDM, GPU allocations count against commit, and C: (pagefile) has little room (D-021).
    model = AutoModelForCausalLM.from_pretrained(t["init"], dtype=torch.bfloat16).to("cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    emb = model.get_input_embeddings().weight
    emb.requires_grad_(False)   # tied with lm_head; frozen (D-021)
    for p in model.parameters():
        if p is not emb:
            p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    logger.info("trainable params: %.1fM of %.1fM", sum(p.numel() for p in params) / 1e6,
                sum(p.numel() for p in model.parameters()) / 1e6)
    opt = torch.optim.Adafactor(params, lr=t["lr"], weight_decay=0.0)
    base_lr = t["lr"]

    data = build_dataset(cfg, tok, logger)
    steps_per_epoch = len(data) // t["batch_size"]
    total = steps_per_epoch * t["epochs"]
    warmup = max(1, int(t.get("warmup_frac", 0.03) * total))
    logger.info("steps: %d (%d/epoch), warmup %d", total, steps_per_epoch, warmup)

    model.train()
    step, tokens, start = 0, 0, time.perf_counter()
    for epoch in range(t["epochs"]):
        for batch in batches(epoch_order(len(data), seed, epoch), t["batch_size"]):
            for g in opt.param_groups:
                g["lr"] = base_lr * lr_factor(step, total, warmup)
            n_tok = sum(sum(1 for y in data[i][1] if y != -100) for i in batch)
            loss_sum = 0.0
            for i in batch:
                ids = torch.tensor(data[i][0], device="cuda")
                labels = torch.tensor(data[i][1], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = sequence_loss(model, ids, labels)
                w = sum(1 for y in data[i][1] if y != -100) / max(1, n_tok)   # token-weighted mean
                (loss * w).backward()
                loss_sum += loss.item() * w
                tokens += len(data[i][0])
            gnorm = torch.nn.utils.clip_grad_norm_(params, t.get("clip", 1.0)).item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % t.get("log_every", 20) == 0 or step == total:
                el = time.perf_counter() - start
                log_metrics(run_dir, step, loss=round(loss_sum, 4), grad_norm=round(gnorm, 3),
                            lr=opt.param_groups[0]["lr"], tokens_per_s=round(tokens / el, 1),
                            peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
                logger.info("step %d/%d loss %.4f gnorm %.2f %.0f tok/s peak %.2f GiB", step, total, loss_sum,
                            gnorm, tokens / el, torch.cuda.max_memory_allocated() / 2**30)

    # Release optimizer state and gradients before saving: on WDDM, GPU memory counts against the
    # Windows commit limit, and saving needs ~1 GB of host memory.
    del opt
    for p in params:
        p.grad = None
    model.to(torch.bfloat16)
    torch.cuda.empty_cache()
    model.config.use_cache = True
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    for f in ("LICENSE",):
        src = Path(t["init"]) / f
        if src.exists():
            shutil.copyfile(src, out_dir / f)
    (out_dir / "sft_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    write_checkpoint_metadata(out_dir / "model.safetensors", meta, step=step, tokens_seen=tokens,
                              extra={"init": t["init"], "minutes": round((time.perf_counter() - start) / 60, 1)})
    logger.info("saved %s", out_dir)
    print(out_dir)


if __name__ == "__main__":
    main(sys.argv[1])

# Roadmap

**Revised 2026-12-02** after the pivot to a pretrained open base (DECISIONS D-012..D-015). The
original from-scratch roadmap is retired; from-scratch work survives only as an optional,
small-scale research track at the end.

Every phase ends with a completion report and **stops for explicit approval** before the next one
starts. Items marked ⚠ need approval inside the phase (downloads, installs, long GPU runs, money).

## Phase 0: Research foundation and engineering scaffolding ✅
Environment, research survey, docs, scaffold, reproducibility conventions, feasibility, tests.

## Phase 1: Tooling, base model and evaluation harness ✅ (docs/PHASE1_REPORT.md)
- ⚠ Install pinned PyTorch (CUDA build), numpy, safetensors, transformers, `wheel` into `venv/`
  (exact download size reported before installing).
- Base-model licence check (CONSTRAINTS L6) for the chosen family; record in manifests.
- ⚠ Download the starting family: recommended **Qwen2.5-0.5B** base + Instruct + Coder +
  Coder-Instruct (~4 GB total, confirmed before asking).
- Pre-register target tasks and comparison models (tool calling, reasoning, code, conversation),
  plus a held-out set we never tune on.
- Build a reproducible eval harness; measure every downloaded variant as the baseline.
- Measure GPU throughput and memory for inference and a short fine-tuning step.
- Exit: one command reproduces baseline scores for all variants.

## Phase 2: Model merging (local, near-free) ✅ partial: see docs/PHASE2-4_REPORT.md
- Implement merge methods with tests (D-014): weighted average, SLERP, task arithmetic, TIES, DARE,
  streaming tensor-by-tensor.
- Merge the same-base variants; sweep weights/densities; evaluate each on the harness.
- Exit: a merge that beats every ingredient on the pre-registered tasks without regressing the
  held-out set, or a documented negative result.

## Phase 3: Full-parameter fine-tuning at ~0.5B (local) ⏸ blocked locally by pagefile on C: (report)
- ⚠ Licence-checked datasets for tool use (verified-execution style), reasoning (verified
  answers), conversation.
- Full-parameter SFT (8-bit AdamW, activation checkpointing, bf16) of the base and/or best merge;
  then preference optimisation (DPO family). LoRA only as a probe.
- Re-merge fine-tuned variants if it helps ("fine-tune then merge").
- Exit: measured gains over Phase 2 on target tasks, with full provenance.

## Phase 4: Quantisation and deployment at ~0.5B ✱ simulated Q8_0/Q4_0 measured; GGUF export pending
- 8-bit / 4-bit; measure quality loss per task; GGUF (llama.cpp) and ExecuTorch export; verify on
  the 8 GB laptop and, if available, a phone.
- Exit: a usable small model end to end. This is the "proof it works" checkpoint.

## Phase 5: Step up to ~1–2B
- Choose an Apache/MIT 1–2B family (SmolLM2-1.7B or Qwen3-1.7B, re-checked then).
- Merging is local. ⚠ Full fine-tuning needs external compute: verify free options (Kaggle GPU/TPU
  quotas) before planning; no paid compute without approval.
- Exit: costed plan, then the repeated recipe with evaluation.

## Phase 6: Prune-and-distill (optional)
- If a smaller/faster model is needed for mobile: structured pruning of a larger open model,
  recovery by distillation from it (logit or sequence level), evaluated against the ~0.5B line.

## Phase 7: Benchmarking, model card and release decision
- Run the pre-registered evaluation against the pre-registered comparison models.
- Model card: base model and licence, every merge ingredient, data, compute, limitations.
- Release under terms compatible with every upstream licence (CONSTRAINTS L5–L7).

## Deferred research track: from-scratch training at small scale
Kept from the Phase 0 plan (D-008..D-010) for learning and ablations at 10–100M on the laptop.
Not on the critical path.

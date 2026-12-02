# Decisions

Architecture Decision Records, newest last. Status is one of **Accepted** (in force),
**Proposed** (working assumption, must be validated before it is relied on), **Superseded**.
Never edit an accepted decision's reasoning after the fact; add a new record that supersedes it.

Template:

```
## D-NNN Title
Date · Status · Phase
Context: why a decision is needed.
Decision: what we chose.
Alternatives: what else was considered and why not.
Consequences: costs, risks, follow-ups.
```

---

## D-001 Project-local virtual environment; nothing global
2026-12-02 · Accepted · Phase 0

Context: The user requires all Python work in `venv/` and nothing installed globally. C: has ~6 GB free.
Decision: `G:\Projects\Tiles\venv` (Python 3.11.0, stdlib `venv`). All caches and temp files are
redirected into `G:\Projects\Tiles\.cache` by `scripts/activate.ps1` (pip, HF, torch, Triton,
CUDA JIT cache, TMP/TEMP). `PIP_REQUIRE_VIRTUALENV=true` stops accidental global installs.
Alternatives: conda (not installed, large, global by default); uv (not installed; would need a
download and approval; can be adopted later for lockfiles).
Consequences: every new package needs approval, then `pip install` inside the activated venv.

## D-002 Phase 0 has zero third-party dependencies
2026-12-02 · Accepted · Phase 0

Context: Phase 0 forbids unapproved downloads; the reproducibility foundation must still be tested.
Decision: `tiles` package uses only the standard library (`tomllib`, `json`, `hashlib`, `logging`).
Tests use stdlib `unittest` (they also run under pytest if it is installed later).
Alternatives: pytest + pydantic + PyYAML; nicer, but needs installs.
Consequences: no schema library; validation is hand-written and small. Revisit in Phase 1.

## D-003 Configs are TOML, identified by a content hash
2026-12-02 · Accepted · Phase 0

Decision: experiment configs live in `configs/*.toml`; required `[experiment] name, seed`;
`config_hash` = SHA-256 of canonical JSON (key-order and formatting independent).
Alternatives: YAML (needs PyYAML; implicit typing surprises), Hydra/OmegaConf (heavy, framework
lock-in), Python configs (not data; hard to hash/diff).
Consequences: no inheritance/composition yet. Add it only when duplication actually hurts.

## D-004 Run records are plain files; no tracking service
2026-12-02 · Accepted · Phase 0

Decision: each run gets `experiments/<timestamp>_<name>/` with `config.toml`, `metadata.json`
(git commit + dirty flag, config hash, seed, environment), `run.log`, `metrics.jsonl`; checkpoints
get a `<file>.meta.json` sidecar. Directory is git-ignored; summaries worth keeping are written up
in `docs/experiments/`.
Alternatives: Weights & Biases (hosted service, account, potential cost; violates constraint 10
unless approved), MLflow (server, heavier), TensorBoard (fine as an optional viewer later).
Consequences: plotting is DIY until a viewer is approved.

## D-005 Dataset manifests are committed; data is not
2026-12-02 · Accepted · Phase 0

Decision: `data/raw`, `data/processed` are git-ignored. Every dataset has
`data/manifests/<name>.json` with source URL, licence, `license_verified`, retrieval time and
per-file SHA-256. Data with `license_verified: false` must not be used for training.
Alternatives: DVC / git-LFS (extra tooling; may need remote storage).
Consequences: manifests prove provenance and integrity; the bytes themselves are re-obtained from
source when needed.

## D-006 `src/` layout, package `tiles`, path via `.pth` file
2026-12-02 · Accepted · Phase 0

Context: `pip install -e .` failed offline: setuptools 65.5 in the fresh venv needs the `wheel`
package (`error: invalid command 'bdist_wheel'`), which would require a download.
Decision: add `venv\Lib\site-packages\tiles-src.pth` containing the absolute `src` path (this
is exactly what an editable install does). Documented in CONTRIBUTING.md setup.
Alternatives: approve installing `wheel` (tiny) and use a real editable install; set PYTHONPATH.
Consequences: when `venv` is recreated, re-create the `.pth` file (one command).

## D-007 Git: local repository, `main` branch, no remote yet
2026-12-02 · Accepted · Phase 0

Decision: `git init -b main` in the project root. No commits or remote were made by Phase 0;
creating a remote, committing and pushing are left to the owner.
Consequences: run metadata reports `commit: UNKNOWN` until the first commit exists.

## D-008 Baseline architecture direction: standard dense decoder
2026-12-02 · **Superseded by D-012** (kept for the deferred from-scratch track) · was Phases 1 and 4

Context: Research (RESEARCH_LOG R-02, R-03, R-08) shows a well-established recipe for small dense
decoders, and that deployment runtimes support it.
Decision (working baseline only): decoder-only Transformer, pre-norm RMSNorm, SwiGLU FFN, RoPE,
grouped-query attention, tied input/output embeddings, no biases, random initialisation.
Depth/width ratio, KV-head count, vocabulary size and FFN ratio are **open** ablation variables.
Alternatives considered: MQA (smaller KV but larger quality drop), learned/ALiBi positions,
MoE (violates the "dense" objective), block-wise weight sharing (MobileLLM-LS; worth an ablation),
state-space / hybrid layers (deployment runtime cost, R-08).
Consequences: not "adopting an existing model": dimensions, data and training are ours; the
components are generic. Any departure must show a measured win and its deployment cost.

## D-009 Tokenizer: train our own byte-level BPE, vocab < 65,536
2026-12-02 · **Superseded by D-012** (a pretrained base brings its own tokenizer) · was Phase 2

Decision: train on our own licensed data mix; byte fallback (no unknown tokens); reserve chat/tool
special tokens; candidates 32k / 49k / 64k decided by ablation (R-04). Staying below 65,536 keeps
uint16 token storage.
Alternatives: reuse an existing tokenizer (allowed licence-wise for many, but couples us to another
model's data distribution; acceptable fallback if ablations show no difference).

## D-010 Scale strategy: earn the target size with measurements
2026-12-02 · **Superseded by D-012 / D-015** · was Phases 1–5

Context: compute_feasibility.md shows local hardware supports ≤300M comfortably; 1.2–1.8B needs
external compute, and over-training like 2B-class models is infeasible.
Decision: (1) validate the full pipeline at 10–100M locally; (2) run ablations and fit small
scaling laws ≤150M; (3) secure and measure free compute (Kaggle TPU, TRC) before choosing between
~300M–500M (likely free-compute reachable) and 1.2–1.8B (needs substantially more); (4) pick the
final size from the compute actually secured, not from ambition.
Consequences: the headline "beat 2B-class models" goal is reframed as targeted wins on chosen,
pre-registered tasks at disclosed training compute.

## D-011 Windows-native first, WSL2 as fallback
2026-12-02 · **Proposed** · Phase 1

Context: machine is Windows 11 with WSL2 (Debian) available. Some tooling is Linux-first
(Triton/torch.compile, flash-attn wheels, DeepSpeed, bitsandbytes historically).
Decision: start native (simpler, user's environment); measure throughput; move to WSL2 only if it
gives a measured, material speed-up or unblocks a needed library. If WSL2 is used, its venv and
data must also live under `G:\Projects\Tiles` (e.g. `/mnt/g/Projects/Tiles`), and the WSL disk
image location must be checked so nothing grows on C:.

## D-012 Pivot: start from an openly licensed pretrained base, not random init
2026-12-02 · **Accepted** (owner's explicit approval of the fallback in constraint M1) · all phases

Context: The owner is a student with almost no budget. compute_feasibility.md shows from-scratch
training of a competitive 1–2B model is far out of reach (2B-class models use ~1e22–1e23 FLOPs).
The owner asked to "take a model that's already trained and change its weights", explicitly not
LoRA, starting with model merging, and only then thinking about ~1B.
Decision: Tiles starts from an **Apache-2.0 or MIT** pretrained model and improves it, in this
order of cost:
1. **Model merging** of fine-tuned variants that share the same base (D-014). Near-free: CPU/RAM
   arithmetic on weights, no training.
2. **Full-parameter fine-tuning** (SFT, then preference optimisation) of the base or the merge on
   targeted data (tool use, reasoning, conversation).
3. **Prune-and-distill**: shrink a larger open model, then recover quality by distillation, if a
   smaller/faster model is needed for mobile.
LoRA stays allowed only as a cheap probe (e.g. to create a merge ingredient quickly), never the
primary training method.
Alternatives: from-scratch training (D-008..D-010; kept as a deferred research track, small
scale only); LoRA-first (owner ruled out); paid compute (constraint B2).
Consequences:
- The model is a **derivative** of the base. Our modifications are ours, but the release must
  carry the base's licence text and attribution (Apache-2.0 §4: keep LICENSE, NOTICE, state
  changes). We cannot describe it as trained from scratch.
- The tokenizer and architecture come from the base; D-009 is moot for this track.
- Downloads of base weights still need explicit approval per model (constraint B4).

## D-013 Base-model licence policy and shortlist
2026-12-02 · **Accepted** (policy) / **Proposed** (shortlist) · Phase 1

Policy: a base or merge ingredient is usable only if (a) its licence is Apache-2.0 or MIT,
(b) a human has read the actual LICENSE file in the repo (not just the Hub tag) and recorded the
link and date in its manifest, (c) every model in a merge also passes (a)–(b), and (d) the card does
not add usage restrictions on top. Custom licences (Llama community licence, Gemma terms, "research
only" Qwen variants, CC-BY-NC) are excluded even if the model is good.

Shortlist. Licence and parameter count read from Hugging Face Hub metadata on 2026-12-02
(the LICENSE file itself is still to be read per policy (b)):

| Model family | Params | Hub licence | Same-base variants available to merge | Fits local full fine-tune (8 GB)? |
|---|---|---|---|---|
| **Qwen/Qwen2.5-0.5B** (+ `-Instruct`, `Qwen2.5-Coder-0.5B`, `Qwen2.5-Coder-0.5B-Instruct`) | 494M | apache-2.0 (all four) | **4**, all descended from Qwen2.5-0.5B | Yes with 8-bit Adam (~3 GB states); tight with standard AdamW (~8 GB) |
| HuggingFaceTB/SmolLM2-135M / -360M (+ `-Instruct`) | 135M / 362M | apache-2.0 | 2 per size | Yes, comfortably |
| Qwen/Qwen3-0.6B-Base | 596M | apache-2.0 | instruct variant not checked yet | Yes with 8-bit Adam |
| HuggingFaceTB/SmolLM2-1.7B (+ `-Instruct`) | 1.71B | apache-2.0 | 2 | No (merge yes, full FT needs external compute) |
| Qwen/Qwen3-1.7B-Base (+ `Qwen3-1.7B`) | 1.72B / 2.03B incl. embeddings | apache-2.0 | 2 | No |
| allenai/OLMo-2-0425-1B | 1.48B | apache-2.0 | fully open data and checkpoints | No |
| TinyLlama/TinyLlama_v1.1 | 1.1B | apache-2.0 | several community fine-tunes (licences vary) | No |
| EleutherAI/pythia-410m | 506M | apache-2.0 | research baseline only; weaker than the above | Yes |
| ~~meta-llama/Llama-3.2-1B~~ | 1.24B | llama3.2 (custom, gated) | | **Excluded** by policy |

Recommended starting family: **Qwen2.5-0.5B**. It is the only shortlisted family with four
Apache-2.0 variants from one base (general, instruct, code, code-instruct), which is the ideal
merge test bed; it fits the laptop for both merging and later full fine-tuning; download is about
1 GB per variant in bf16 (~4 GB for all four, exact size to be confirmed before asking approval).
Step-up candidates for "~1B": SmolLM2-1.7B or Qwen3-1.7B families (merge locally; fine-tune
externally or with free TPU/GPU time).

## D-014 Merging method and tooling
2026-12-02 · **Proposed** · Phase 1

Decision: implement the simple merge methods ourselves in a small, tested module (weighted average
"model soup", SLERP for two models, task arithmetic, TIES, DARE), streaming tensor-by-tensor from
safetensors so RAM stays low (three 1.7B models would be ~10 GB in bf16 if loaded at once on a
15.4 GB machine). Use mergekit only as a cross-check.
Alternatives: mergekit as the main tool (feature-rich; relicensed back to GNU LGPL v3 on
2025-10-31 per Arcee's announcement, licence to be confirmed in its repo before installing; LGPL
is fine for using it as a tool); hand-editing weights without a method (not reproducible).
Consequences: merges are CPU/RAM work, minutes not hours; every merge is a config + run like any
experiment, and is only "better" if the eval harness says so on held-out tasks.

## D-015 Scale path: prove at ~0.5B, then step to ~1–2B
2026-12-02 · **Accepted** · Phases 1–6

Decision: show that merging (then full fine-tuning) measurably improves a ~0.5B base on our
pre-registered tasks, entirely on the laptop. Only after that, repeat the recipe on a ~1–2B
Apache base, where merging is local but full fine-tuning likely needs free external compute
(Kaggle) and is planned then.

## D-016 No implicit network access from ML libraries
2026-12-02 · **Accepted** · Phase 1

Context: transformers 5.25 depends on the `kernels` package. On the first `model.train()` it
downloaded third-party "hub kernels" (kernels-community/liger-kernels, rotary) into the HF cache
and tried to import them (failed: no Triton on Windows). That is unreviewed code from the network.
Decision: `scripts/activate.ps1` sets `HF_HUB_OFFLINE=1`, `USE_HUB_KERNELS=NO`,
`HF_HUB_DISABLE_TELEMETRY=1`. Downloads happen only through our scripts, with
`$env:HF_HUB_OFFLINE="0"` set for that one command. The fetched kernel code was deleted.
Consequences: forgetting to activate the environment re-enables this behaviour; always activate.

## D-017 Evaluation harness v0 and pre-registration
2026-12-02 · **Accepted** · Phase 1

Decision: own minimal harness (`src/tiles/eval/`), tasks GSM8K / BFCL-simple / ARC-Challenge,
fixed dev (100) and test (300) splits per task, greedy decoding; rules in
`docs/eval/PREREGISTRATION.md`. Tuning only on dev; test reported once per candidate.
Alternatives: lm-evaluation-harness (large dependency tree, many tasks we don't need; may be used
later as a cross-check), BFCL's official checker (more categories; ours implements the
`simple` AST rules and is unit-tested).
Consequences: our numbers are not directly comparable to published leaderboard numbers (different
prompts and subsets). They are comparable across our own models, which is what merging needs.

## D-018 pip and torch install details on this machine
2026-12-02 · **Accepted** · Phase 1

The venv's original pip 22.3 hit `MemoryError` while downloading the ~2 GB torch wheel (it
buffers it in RAM to cache it), which made Windows grow `C:\pagefile.sys`. Fix: upgrade pip inside
venv (26.3) and install torch with `--no-cache-dir`. Torch 2.14.1+cu130 is used: the driver supports
CUDA 13.3. Exact versions in `requirements.lock`.

## D-019 Merging result: Coder variants cannot be merged with Instruct
2026-12-02 · **Accepted** (evidence) · Phase 2

Evidence (dev split, `docs/experiments/2026-12-02_merge-round1.md`): all 10 round-1 merges of
Instruct with Coder (linear, SLERP, task arithmetic at 0.7/1.0, TIES d=0.5/0.7, DARE, 3-way TIES)
collapsed (GSM8K 0–31%, BFCL 0–60% vs 49% / 71% for the best ingredients). `scripts/task_vector_stats.py`
shows why: relative weight distance from the base is 4.2% for Instruct but **46%** for Coder and 56% for
Coder-Instruct (task-vector cosine 0.13). Qwen2.5-Coder was continued-pretrained on trillions of
tokens, so it is no longer "a fine-tune of the base" in the sense merging needs.
Decision: merge only models within a few percent of a shared parent. The productive route is
**fine-tune then merge**: make our own specialised fine-tunes from one parent (Instruct), then merge
those. A merge sanity check (Instruct ⊕ Instruct) reproduces Instruct exactly (BFCL dev 41%).

## D-020 Phase 3 fine-tuning data
2026-12-02 · **Accepted** · Phase 3

- GSM8K **train** (MIT, human-written solutions; eval uses the disjoint test split). Calculator
  annotations `<<…>>` stripped; answers end "The answer is N." to match the eval prompt.
- NousResearch/hermes-function-calling-v1 (Apache-2.0), files `func-calling-singleturn.json` and
  `glaive-function-calling-5k.json`: first user turn whose reply is exactly one tool call, converted
  to the eval's call format `[f(a=1)]` with the tool schemas in the system prompt (3,764 examples).
  Any example whose question equals a BFCL test question is dropped (none found by exact match).
- Provenance risk: Hermes/Glaive data is synthetic and the generating models are not named on the
  card. Fine for research; re-check before any public release (CONSTRAINTS L5).
- Not used: Salesforce xlam-60k (gated, needs accepting terms), MetaMathQA (GPT-3.5 outputs),
  smol-smoltalk (Llama-3.1-405B outputs, licence attribution obligations).
- Format alignment caveat: training targets use the same output format the eval prompt requests,
  so part of any BFCL gain may be format compliance rather than new capability.

## D-021 Local full fine-tuning recipe for ~0.5B on 8 GB (Windows)
2026-12-02 · **Accepted** · Phase 3

fp32 master weights for all transformer blocks (358M params), **tied embedding/LM head frozen** in
bf16 (136M params: it is 28% of the model and the main memory cost), bf16 autocast, gradient
checkpointing, `torch.optim.Adafactor` (factored second moment, no first moment; lr is a relative
step: 1e-3 ≈ AdamW 2e-5 at this weight scale), gradient clipping 1.0, token-weighted loss over
assistant tokens only, chunked cross-entropy (512 tokens at a time under checkpointing).
Measured: peak 4.0 GiB, ~1,900 tokens/s. Windows detail: GPU allocations count against the commit
limit and C: has little pagefile room, so the model is loaded in bf16 and only trainable weights are
upcast, and optimizer state is freed before saving.
Alternatives: AdamW fp32 (≈7 GB, does not fit beside other apps), bitsandbytes 8-bit AdamW (extra
install; keep for the RunPod stage), LoRA (ruled out as primary).
This is "full-parameter" for all transformer blocks; the frozen embedding is a deliberate,
documented exception.

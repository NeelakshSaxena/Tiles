# Phase 0 completion report

Date: 2026-12-02 · Location: `G:\Projects\Tiles` · Status: **complete, awaiting approval for Phase 1**

Nothing was trained, no datasets or model weights were downloaded, no packages were installed,
no money was spent, nothing was pushed.

## 1. What was completed

| Task | Result | Evidence |
|---|---|---|
| 1 Inspect environment | Done | `docs/research/environment_report.md`, `logs/env_report.json` (git-ignored, regenerate with `scripts/env_report.py`) |
| 2 Research constraints | Done (initial survey, 12 topics, ~45 cited sources, mostly primary papers and official repos) | `RESEARCH_LOG.md` |
| 3 Research documentation | Done | `README.md`, `ROADMAP.md`, `RESEARCH_LOG.md`, `DECISIONS.md` (11 records), `CONSTRAINTS.md` |
| 4 Project scaffold | Done; git initialised, `.gitignore` verified by test | tree below, `tests/test_repo_hygiene.py` |
| 5 Reproducibility foundation | Done, stdlib only | `src/tiles/{config,seeding,run,manifest}.py`, `docs/conventions.md` |
| 6 Compute feasibility | Done (estimates with ranges, assumptions stated) | `docs/research/compute_feasibility.md` |
| 7 Engineering rules | Done | `CONTRIBUTING.md` |
| Tests | 26/26 pass | §6 |

Extra (because of the "nothing global / nothing on C:" rule): `venv/` created inside the project,
and `scripts/activate.ps1` redirects pip/HF/torch/Triton/CUDA caches and TMP/TEMP into
`G:\Projects\Tiles\.cache`, with `PIP_REQUIRE_VIRTUALENV=true`.

## 2. Files created

```
.gitignore  pyproject.toml
README.md  ROADMAP.md  RESEARCH_LOG.md  DECISIONS.md  CONSTRAINTS.md  CONTRIBUTING.md
configs/example.toml
docs/conventions.md  docs/PHASE0_REPORT.md
docs/research/environment_report.md  docs/research/compute_feasibility.md
docs/architecture/README.md  docs/experiments/README.md
src/tiles/__init__.py  config.py  seeding.py  run.py  manifest.py
scripts/activate.ps1  env_report.py  new_run.py  make_manifest.py
tests/test_config.py  test_seeding.py  test_run.py  test_manifest.py  test_repo_hygiene.py
data/manifests/README.md
.gitkeep in data/raw, data/processed, checkpoints, logs, experiments
venv/ (git-ignored)   .git/ (git init -b main, no commits)
```

## 3. Research findings (headline)

1. The modern small-dense recipe (pre-norm RMSNorm, SwiGLU, RoPE, GQA, tied embeddings) is well
   evidenced and supported by mobile runtimes; adopted as a **Proposed** baseline, with depth/width,
   KV heads, vocab size and weight sharing left to ablation (D-008).
2. Below ~1B, depth beats width and embedding sharing matters (MobileLLM). At our vocab sizes the
   embedding matrix is a large share of a 1–2B model, so tying and vocab size are real levers.
3. Optimal vocab grows with compute (Tao et al. 2024); we will train our own byte-level BPE,
   < 65,536 tokens, size chosen by ablation (D-009).
4. Strong 1–2B models are massively over-trained: SmolLM2-1.7B used ~11T tokens (~1e23 FLOPs,
   ~$250k reported). Data curation has outsized impact for small models.
5. Tool calling is the most promising area to beat larger models: APIGen-verified data let a 1B
   model beat GPT-3.5-Turbo on BFCL (their report); MobileLLM-350M approached LLaMA-2-7B on an
   API-calling task.
6. Reasoning for small models: distilling verified traces from stronger teachers has worked better
   than RL alone (DeepSeek-R1 report). Teacher licences/terms must permit training on outputs.
7. Deployment: 1–2B fits 8 GB trivially; GQA keeps long-context KV cache small; 4-bit weights for
   mobile via llama.cpp or ExecuTorch, which only run architectures they support.

## 4. Hardware findings

- ASUS ROG Zephyrus G16 laptop; Windows 11 build 26300.
- **GPU: RTX 4060 Laptop, 8,188 MiB VRAM, compute capability 8.9 (bf16 OK), 100 W cap**, driver
  610.74, CUDA 13.3 driver support; no CUDA toolkit (`nvcc`) installed; iGPU drives display so all
  8 GB is free.
- CPU: Core Ultra 7 155H, 16C/22T. **RAM: 15.4 GB.**
- Disk: G: ~281 GB free (project); **C: only ~6 GB free**.
- Python 3.11.0; git 2.55; Docker, WSL2 (Debian), CMake, Node available. **No ML libraries.**
- UNKNOWN: sustained GPU throughput, thermal behaviour, whether G: is on the NVMe or the USB disk.

## 5. Compute feasibility (summary)

| Size | Chinchilla FLOPs | Local (est. 5–12 TFLOPS) | Verdict |
|---|---|---|---|
| 100M | 1.2e18 | 1–3 days | Local |
| 300M | 1.1e19 | 10–25 days; fits 8 GB | Local (one long run) or free TPU |
| 500M | 3.0e19 | 1–2+ months; 8 GB tight | Free TPU (unverified) / external |
| 1.2B | 1.7e20 | 0.5–1+ year; does not fit | External or ~1 month of free TPU quota (unverified) |
| 1.5B | 2.7e20 | does not fit | External / free TPU (unverified) |
| 1.8B | 3.9e20 | does not fit | External / free TPU (unverified) |

- Over-training like current 2B-class models (1e22–1e23 FLOPs) is **infeasible** on this budget.
  Honest reading of the objective: aim for wins on selected, pre-registered tasks (tool use,
  specific reasoning formats) at disclosed compute, not broad 2B-class leadership.
- Full-parameter post-training of a 1B+ model also needs external compute (no LoRA as primary).
- Running the laptop 24/7 ≈ Kaggle's free GPU tier; only free TPU time is an order-of-magnitude step.

## 6. Tests executed and results

Command: `venv\Scripts\python -m unittest discover -s tests -v`
Result: **`Ran 26 tests in 1.555s — OK`**

Covered: config loading/validation/hash stability (7), seeding reproducibility and derived seeds
(5), run directory + metadata + logging + metrics + checkpoint sidecar (7), manifest build /
verify / tamper detection / path-escape rejection (5), required files present and `.gitignore`
rules (2).

Also run by hand: `scripts/env_report.py` (output matches manual inspection),
`scripts/new_run.py configs/example.toml` (run directory created, then deleted),
`scripts/make_manifest.py build/verify` (clean = OK, modified file = "size mismatch", exit 1),
`scripts/activate.ps1` (venv active, caches point into `.cache`).

Failures met and fixed along the way:
- First test run: `ModuleNotFoundError: tiles`. Cause: package not on the venv path. Tried
  `pip install -e . --no-index --no-build-isolation` (offline); failed with
  `error: invalid command 'bdist_wheel'` because the fresh venv lacks the `wheel` package.
  Fixed with a `tiles-src.pth` file in the venv (D-006). No download made.
- `test_required_files_exist` failed until the docs were written (expected, the test guards them).

## 7. Outstanding problems

1. **No commits yet.** The repo is initialised but empty of commits; run metadata shows
   `commit: UNKNOWN` until the first commit. Needs the owner's go-ahead to commit (and a remote, if
   wanted).
2. The offline editable-install attempt let pip write a small temp folder under
   `C:\Users\<user>\AppData\Local\Temp` (pip deletes it). Since then `activate.ps1` redirects TMP/TEMP
   into the project; always activate before using pip.
3. Local GPU throughput, thermals and native-Windows vs WSL2 performance are UNKNOWN until Phase 1.
4. Free-compute availability (Kaggle TPU, TPU Research Cloud) is unverified.
5. Research entries marked ◦ in `RESEARCH_LOG.md` cite well-known papers from prior knowledge
   (arXiv ids given) and were not re-fetched; ✔ entries were checked on 2026-12-02.
6. Teacher-model licences for synthetic data are not yet reviewed.

## 8. Recommended next phase

**Phase 1: Minimal training stack and hardware truth** (ROADMAP.md). Approvals it will need:

1. Install into `venv/` (downloads go to `G:\Projects\Tiles\.cache`): PyTorch with a CUDA build,
   numpy, and `wheel` (so the package installs normally). Expected download ~2.5–3 GB, exact size
   reported before installing.
2. A small (tens of MB) licence-checked text sample for smoke training.
3. GPU benchmark runs of minutes to ~2 hours (thermal test) on the laptop.

Phase 1 exit: a from-scratch ~10M model that trains with falling loss, deterministic
checkpoint/resume, and measured tokens/s that replace the estimates in compute_feasibility.md.

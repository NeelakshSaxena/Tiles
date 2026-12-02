# Tiles

A compact, dense, mobile-efficient language model, built on a near-zero (student) budget by
**improving an openly licensed pretrained model** (Apache-2.0 / MIT): first by merging fine-tuned
variants of the same base, then full-parameter fine-tuning, then prune-and-distill. Not LoRA-first.
(Direction changed on 2026-12-02 from training from scratch; see DECISIONS D-012.)

## Objective

- Beat most existing 2B-class models on **selected, pre-registered** tasks, and compete with
  selected 4B–8B models on carefully chosen benchmarks.
- Be strong at reasoning, tool use, coding and natural conversation.
- Run within **8 GB VRAM**, and eventually efficiently on **mobile devices**.
- Spend as little money as possible; assume no paid compute.

The research questions are how far cheap weight-space methods (merging) and targeted full
fine-tuning can push a small open model on reasoning, tool use, code and conversation, and how
small it can get for mobile. The result is a derivative of its base model and carries that
model's licence and attribution.

## Philosophy

1. **Evidence over claims.** Nothing is "done", "better" or "faster" without a reproducible
   measurement. Unknowns are written as UNKNOWN.
2. **Reuse what is already paid for.** Pretraining costs ~1e22+ FLOPs
   (`docs/research/compute_feasibility.md`); open bases give us that for free. Merging, data
   quality and verified fine-tuning data do the rest.
3. **Small first, then scale what is proven.** Prove the recipe at ~0.5B on the laptop, then step
   up to ~1–2B.
4. **Deployability is a design input.** An architecture that standard runtimes cannot run on a
   phone has a cost that must be paid explicitly.
5. **Lightweight engineering.** Plain files, the standard library where possible, no frameworks
   or services until a measured need appears.

## Current status

**Phases 0–1 complete; Phases 2–4 done at ~0.5B** (`docs/PHASE2-4_REPORT.md`). Best model: **Tiles-0.5B v2** (full fine-tune of Qwen2.5-0.5B-Instruct on its own verified math solutions + tool calls): test GSM8K 46.0 / BFCL 79.0 / ARC 33.7 vs Instruct 43.7 / 45.7 / 32.0; 8-bit lossless.

| Area | State |
|---|---|
| Environment | Inspected: RTX 4060 Laptop 8 GB, 15.4 GB RAM, Windows 11 (`docs/research/environment_report.md`) |
| Research | Initial survey with sources (`RESEARCH_LOG.md`) |
| Feasibility | From scratch: local ≤300M only. New plan: merging is local at every shortlisted size; full fine-tuning local to ~0.5B |
| Base model | Shortlist of Apache-2.0 bases in DECISIONS D-013; recommended start Qwen2.5-0.5B family (nothing downloaded yet) |
| Code | Reproducibility foundation only: config, seeding, run metadata, logging, dataset manifests |
| Tests | stdlib `unittest`, all passing |

## Phases

0 Foundation ✅ · 1 Tooling, base model and eval harness · 2 Model merging · 3 Full fine-tuning
at ~0.5B · 4 Quantisation and deployment · 5 Step up to ~1–2B · 6 Prune-and-distill (optional) ·
7 Benchmarking and release. Details: `ROADMAP.md`.

## Repository layout

```
README.md  ROADMAP.md  RESEARCH_LOG.md  DECISIONS.md  CONSTRAINTS.md  CONTRIBUTING.md
pyproject.toml   .gitignore
configs/            experiment configs (TOML)          committed
docs/
  conventions.md    reproducibility conventions
  research/         environment report, compute feasibility, research notes
  architecture/     architecture notes and diagrams
  experiments/      written-up experiment results
src/tiles/          the Python package
tests/              unittest suite
scripts/            command-line entry points (activate, env report, new run, manifests)
data/raw/           downloaded data                     git-ignored
data/processed/     tokenized / filtered data           git-ignored
data/manifests/     provenance + hashes for every dataset committed
checkpoints/        model checkpoints                   git-ignored
logs/               ad-hoc logs                         git-ignored
experiments/        per-run directories                 git-ignored
venv/               project virtual environment         git-ignored
.cache/             pip / HF / torch / temp caches      git-ignored
```

## Quick start (Windows PowerShell)

```powershell
cd G:\Projects\Tiles
. .\scripts\activate.ps1
python -m unittest discover -s tests
python scripts\env_report.py
python scripts\new_run.py configs\example.toml
```

If `activate.ps1` is blocked by execution policy, see CONTRIBUTING.md § Setup.

## How development is organised

- One phase at a time; each ends with a report and waits for approval.
- Decisions with alternatives go in `DECISIONS.md`; findings with sources in `RESEARCH_LOG.md`.
- Every experiment is a config + a run directory; results worth keeping are written up in
  `docs/experiments/`.
- Engineering rules: `CONTRIBUTING.md`. Conventions: `docs/conventions.md`.

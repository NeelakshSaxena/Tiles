# Reproducibility conventions

Lightweight on purpose. Code lives in `src/tiles/`; each section names the module that enforces it.

## 1. Configuration (`tiles.config`)

- One TOML file per experiment in `configs/`. Required:
  ```toml
  [experiment]
  name = "lowercase-with-dashes_or_underscores"
  seed = 1234
  ```
- Add sections (`[model]`, `[data]`, `[optim]`, `[train]`, `[eval]`) only when code reads them.
- A config is identified by `config_hash` (SHA-256 of canonical JSON). Changing any value changes
  the hash; reformatting or reordering does not.
- Never edit a config after a run used it; copy it to a new name. The run directory keeps an exact copy anyway.

## 2. Experiment metadata (`tiles.run.create_run`)

Every run starts with `create_run(config_path)` (or `scripts/new_run.py`), which creates
`experiments/<YYYYmmdd-HHMMSS>_<name>/` containing:

| File | Content |
|---|---|
| `config.toml` | exact copy of the config |
| `metadata.json` | `schema_version`, `run_id`, `experiment`, `seed`, `config_hash`, `config_source`, `created_utc`, `git.commit`, `git.dirty`, `environment` (python, platform, executable), `status` |
| `run.log` | log lines |
| `metrics.jsonl` | one JSON object per line: `step`, `time_utc`, metrics |

Rule: results from a run with `git.dirty: true` are exploratory; a result that goes into a
decision or report must come from a clean commit.

Later phases will add library versions (torch, CUDA) and GPU name to `environment`.

## 3. Random seeds (`tiles.seeding`)

- Exactly one root seed per run, from the config. Call `set_seed(seed)` once at start-up.
- Sub-streams (data order, init, dropout, eval sampling) use `derive_seed(seed, "label")`; no
  other magic numbers.
- `deterministic=True` turns on PyTorch deterministic algorithms (slower). Use it for
  reproducibility tests and debugging, not for long runs.
- Claims of improvement need ≥2 seeds when the difference is within run-to-run noise.

## 4. Logging (`tiles.run.setup_logging`, `log_metrics`)

- Use the `tiles` logger (`logging.getLogger("tiles")` or a child like `tiles.data`), never `print`
  in library code. Format: `time | level | logger | message`.
- Metrics go to `metrics.jsonl`, not into log text.
- Log the things needed to debug later: config hash at start, tokens/s, memory, loss, LR, grad
  norm, checkpoint paths, and every exception with traceback.

## 5. Checkpoints (`tiles.run.write_checkpoint_metadata`)

- Checkpoints are written inside the run directory (`experiments/<run>/checkpoints/`) or
  `checkpoints/<run_id>/`; both are git-ignored.
- Every checkpoint file `X` gets `X.meta.json`: `run_id`, `config_hash`, `seed`, `git_commit`,
  `step`, `tokens_seen`, `created_utc`, `extra` (e.g. loss, data position).
- A resumable checkpoint must contain model, optimizer, LR-scheduler, RNG states and the data
  loader position. Use `safetensors` for weights once installed (no pickle for shared weights).
- JSON metadata is written atomically (temp file + replace).

## 6. Dataset manifests (`tiles.manifest`, `scripts/make_manifest.py`)

- Every dataset in `data/raw` or `data/processed` has `data/manifests/<name>.json` with:
  `name`, `version`, `source_url`, `license`, `license_verified`, `retrieved_utc`, `notes`,
  `total_bytes`, `files[{path, bytes, sha256}]`.
- `license_verified` starts `false`; a human sets it to `true` after reading the licence, and
  records the check (link + date) in `notes`.
- Derived datasets (filtered, deduplicated, tokenized) get their own manifest whose `source_url`
  names the parent manifest and whose `notes` name the script + config hash that produced them.
- Verify before training: `python scripts/make_manifest.py verify data/manifests/X.json data/raw/X`.

## 7. Tests

- `tests/test_<module>.py`, stdlib `unittest`, runnable with
  `python -m unittest discover -s tests` (and pytest if installed later).
- Tests are fast (seconds), use temporary directories, never touch network, GPU or real data.
  GPU/long tests (later phases) are opt-in and skipped by default.

## 8. Git

- Branch `main` is always green (tests pass). Work happens on short branches
  `phase<N>/<topic>`; merge when tests pass.
- Commit messages: imperative summary ≤72 chars, body explaining *why*.
- Never commit: data, checkpoints, logs, run directories, venv, caches, secrets (enforced by
  `.gitignore` and `tests/test_repo_hygiene.py`).
- Tag the commit used for any reported result (`result/<short-name>`).

## 9. Caches and locations

Everything stays in `G:\Projects\Tiles`. `scripts/activate.ps1` sets `PIP_CACHE_DIR`, `HF_HOME`,
`TORCH_HOME`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`, `XDG_CACHE_HOME`, `TMP`, `TEMP` to
`.cache\...` and `PIP_REQUIRE_VIRTUALENV=true`. Always activate before installing or running.

# Engineering guide

Short rules for anyone (human or agent) working in this repository. Details of the
reproducibility conventions are in `docs/conventions.md`.

## Setup

```powershell
cd G:\Projects\Tiles
# one-time, only if venv/ does not exist:
python -m venv venv
Set-Content -Encoding ascii venv\Lib\site-packages\tiles-src.pth "G:\Projects\Tiles\src"   # see DECISIONS D-006
# every session:
. .\scripts\activate.ps1
python -m unittest discover -s tests
```

ML packages (approved in Phase 1) are pinned in `requirements.lock`; torch comes from the PyTorch
CUDA index (command in `pyproject.toml`). The activated environment is **offline by default**
(DECISIONS D-016). For an approved download, enable the network for that one command:
`$env:HF_HUB_OFFLINE="0"; python scripts\download_model.py ...; $env:HF_HUB_OFFLINE="1"`.

If PowerShell blocks the activation script, run it for the current process only:
`powershell -ExecutionPolicy Bypass -NoExit -File .\scripts\activate.ps1`.

## Working loop

PLAN → IMPLEMENT → TEST → REVIEW → FIX → DOCUMENT. For every task: read the relevant files, choose
the smallest implementation that fully solves it, run the tests, fix, rerun, remove unnecessary
complexity, then write down the outcome (RESEARCH_LOG, DECISIONS or `docs/experiments/`).

## Coding standards

- Python ≥3.11, type hints on public functions, docstrings that say *why*.
- Standard library first. A new dependency needs a reason in DECISIONS.md and owner approval.
- No speculative abstractions: no plugin systems, registries or base classes until there are two
  real implementations.
- Pure functions where possible; side effects (files, GPU, network) at the edges.
- Library code logs via the `tiles` logger; it does not print.
- Fail loudly with clear errors; never swallow exceptions silently.
- Model code is written by us. Reading other implementations for reference is fine; copying code
  requires a compatible licence and attribution in the file header.

## Testing expectations

- Every module in `src/tiles/` has tests; every bug fix adds a test that fails without the fix.
- Default test run is fast (<1 min), offline, CPU-only, and uses temp directories.
- Numerical code (later phases) gets: shape tests, a tiny overfit test, a determinism test, and a
  comparison against a naive reference implementation.
- Do not report a test as passing unless it ran; paste the actual summary line in reports.

## Documentation expectations

- `RESEARCH_LOG.md`: findings with source URL, date, evidence type, limitations.
- `DECISIONS.md`: any choice with alternatives; status Proposed until validated.
- `docs/experiments/<date>_<name>.md`: one page per experiment worth keeping (template in
  `docs/experiments/README.md`).
- Each phase ends with `docs/PHASE<N>_REPORT.md`.

## Experiment reproducibility

- Every run: a committed config, `create_run()`, one root seed, clean git tree for any result used
  in a decision. See `docs/conventions.md`.
- Report results with the run id, config hash, commit, seeds, and hardware.
- Never compare runs with different eval code or data versions without saying so.

## Git workflow

- `main` stays green. Branches `phase<N>/<topic>`. Small commits, imperative messages.
- No force-push to `main`. Pushing, opening PRs and merging need the owner's go-ahead.
- Large files never enter git (see `.gitignore`); manifests do.

## Dependency management

- Install only inside the activated `venv/` (`PIP_REQUIRE_VIRTUALENV=true` enforces it).
- Ask before installing anything; state package, version and download size.
- Pin exact versions in `pyproject.toml` once ML dependencies arrive; record the CUDA build of
  torch. Add a lock file (e.g. `pip freeze > requirements.lock`) at each phase end.
- No paid services, APIs or SDKs that need billing without approval.

## Dataset provenance and licence verification

- No download without approval, and never outside `G:\Projects\Tiles`.
- Each dataset: manifest first (`scripts/make_manifest.py build`), `license_verified: false`.
- Licence check: read the dataset licence **and** the licences/terms of any upstream sources and
  of any model that generated it (synthetic data). Record link, date and verdict in the manifest
  `notes`, then set `license_verified: true`.
- Teacher models: record model licence + output-use terms in DECISIONS.md before generating data.
- Keep eval sets out of training data; run decontamination and record the result.

## Logging

- Console + `run.log` via `setup_logging(run_dir)`; metrics via `log_metrics()`.
- Log at start: run id, config hash, git commit, seed, environment, GPU. Log during: loss, LR,
  grad norm, tokens/s, memory. Log at end: final status and where outputs are.

## Failure reporting

When something fails and cannot be fixed within scope, write it down (phase report or an issue
note in `docs/experiments/`) with:

1. **Blocker**: what is blocked.
2. **Attempts**: what was tried, in order.
3. **Error details**: exact message, command, environment.
4. **Possible solutions**: with trade-offs.
5. **Needs a human**: the decision or action required.

Do not retry the same failing action unchanged. Never present a workaround as a fix.

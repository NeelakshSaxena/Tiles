# RunPod setup for the ~1.5B step (Phase 5)

Status: prepared 2026-12-02, **not started**. Nothing here has been run on a pod yet, and nothing
costs money until you create a pod in your own RunPod account.

## When to use it

Only after the ~0.5B recipe is proven locally (ROADMAP Phases 2–4): a merge and/or fine-tune that
beats Instruct on the **test** split without hurting math. The laptop can *merge* 1.5B models, but
full fine-tuning of 1.5B (≈1.2B trainable params with the frozen embedding) needs more than 8 GB.

## What will run

| Step | Model(s) | Approx. GPU time on a 48 GB card (estimate, unmeasured) |
|---|---|---|
| Download | Qwen2.5-1.5B + Qwen2.5-1.5B-Instruct (Apache-2.0, ~3.1 GB each) | minutes |
| Baselines (dev + test) | both | < 30 min |
| Extrapolation merge sweep | Instruct over base, λ ∈ {1.1, 1.2, 1.3} | < 30 min |
| Full fine-tune(s) | Instruct, same data/recipe as the 0.5B winner | ~1–3 h each |
| Fine-tune-then-merge + eval | | < 1 h |

Do **not** use Qwen2.5-Math-1.5B or Coder-1.5B as merge ingredients: like Coder-0.5B they are
continued-pretrained far from the base (DECISIONS D-019).

## 1. Create the pod (you, in the RunPod web console)

- GPU: one card with **≥ 40 GB** (e.g. A6000 48 GB, L40S 48 GB, A100 40/80 GB). A 24 GB card
  (RTX 4090/3090) also works for the Adafactor recipe at batch 1 × 1024 tokens.
- Template: the official **RunPod PyTorch** template (any recent CUDA 12.x image).
- Container disk 30 GB; **Volume 60 GB mounted at `/workspace`** (models, data, results).
- Check the hourly price shown in the console before starting, and stop the pod when done
  (a stopped pod with a volume still costs a little for storage).

## 2. Move the code to the pod

The repository has no remote, so upload an archive. On the laptop:

```powershell
cd G:\Projects\Tiles
git archive -o tiles-src.zip HEAD
```

Then in the pod's **Jupyter** (Connect → Jupyter Lab) upload `tiles-src.zip` into `/workspace`, and in
a pod terminal:

```bash
cd /workspace && mkdir -p tiles && cd tiles && unzip -q ../tiles-src.zip
python3 -m venv venv && source scripts/activate.sh
pip install torch==2.14.1 transformers==5.25.0 safetensors==0.8.0 numpy==2.4.6 \
            huggingface_hub==2.5.0 pyarrow==26.0.1 wheel
pip install -e . --no-deps
python -m unittest discover -s tests          # expect all tests OK
```

(On Linux the default PyPI torch wheel ships its own CUDA runtime; no `+cu130` index needed.)

## 3. Data and models (approved, licence-checked sources only)

```bash
HF_HUB_OFFLINE=0 python scripts/fetch_eval_data.py
HF_HUB_OFFLINE=0 python scripts/fetch_sft_data.py
HF_HUB_OFFLINE=0 python scripts/check_licenses.py Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-1.5B-Instruct
#   read models/Qwen__Qwen2.5-1.5B*/LICENSE (must be unmodified Apache-2.0), note the printed shas, then:
HF_HUB_OFFLINE=0 python scripts/download_model.py Qwen/Qwen2.5-1.5B --revision <sha> --license Apache-2.0 --license-verified --notes "LICENSE read <date>"
HF_HUB_OFFLINE=0 python scripts/download_model.py Qwen/Qwen2.5-1.5B-Instruct --revision <sha> --license Apache-2.0 --license-verified --notes "LICENSE read <date>"
```

## 4. Runs

```bash
python scripts/run_eval.py --model models/Qwen__Qwen2.5-1.5B-Instruct --split dev --chat
python scripts/run_eval.py --model models/Qwen__Qwen2.5-1.5B --split dev
# merges: copy configs/merges_r2/expo_i_s12.toml to configs/pod/expo15_s12.toml and change the
# model paths to the 1.5B directories; then
python scripts/merge.py configs/pod/expo15_s12.toml
python scripts/run_eval.py --model models/merges/expo15_s12 --split dev --chat
# fine-tunes: copy the winning configs/sft/*.toml, set train.init to the 1.5B Instruct path
python scripts/sft.py configs/pod/<name>.toml
python scripts/run_eval.py --model models/sft/<name> --split dev --chat
# finally the chosen candidate(s) on the held-out test split, once each
python scripts/run_eval.py --model <best> --split test --chat
python scripts/summarize_results.py
```

## 5. Bring results home, then stop the pod

```bash
cd /workspace/tiles && zip -qr results.zip experiments data/manifests configs
```

Download `results.zip` via Jupyter (small). Download a model directory only if it will be used
locally (a 1.5B model is ~3.1 GB in bf16; it runs on the laptop for inference). Then **stop or
terminate the pod** in the console.

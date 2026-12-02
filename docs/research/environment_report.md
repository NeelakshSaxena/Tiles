# Environment report

Measured: 2026-12-02 (local time, IST) on the project machine, read-only.
Re-generate the machine-readable part any time with:

```powershell
venv\Scripts\python scripts\env_report.py --out logs\env_report.json
```

Sources of each number: `Get-CimInstance` (Windows), `nvidia-smi`, `scripts/env_report.py`,
`git --version`, `wsl -l -v`. Anything not measurable is marked **UNKNOWN**.

## Hardware

| Item | Finding | How measured |
|---|---|---|
| Machine | ASUS ROG Zephyrus G16 (GU605MV), laptop | Win32_ComputerSystem |
| OS | Windows 11 Home Single Language, build 26300 (Python's `platform` reports "Windows-10-10.0.26300", a known naming quirk) | Win32_OperatingSystem |
| CPU | Intel Core Ultra 7 155H, 16 cores / 22 threads, max 3.8 GHz reported | Win32_Processor |
| RAM | 15.4 GB total; ~4.1 GB free at measurement time (desktop apps running) | Win32_OperatingSystem, env_report |
| dGPU | NVIDIA GeForce RTX 4060 Laptop GPU, **8188 MiB VRAM**, compute capability **8.9** (Ada Lovelace, supports bf16 and fp16 tensor cores) | nvidia-smi |
| GPU power cap | 100 W max shown by `nvidia-smi` (`13W / 100W` at idle); `power.limit` query returned N/A | nvidia-smi |
| VRAM in use at idle | 0 MiB, no processes (the Intel iGPU drives the display, so the full 8 GB is available to compute) | nvidia-smi |
| iGPU | Intel Arc Graphics (not useful for training) | Win32_VideoController |
| NVIDIA driver | 610.74, WDDM mode | nvidia-smi |
| CUDA (driver side) | CUDA UMD 13.3 (the newest CUDA runtime the driver supports) | nvidia-smi |
| CUDA toolkit (`nvcc`) | **Not installed.** Not needed for PyTorch wheels, which bundle their own CUDA runtime; needed only to compile custom CUDA kernels | `Get-Command nvcc` |
| Sustained GPU throughput | **UNKNOWN** (needs a matmul benchmark with PyTorch, planned for Phase 1) | n/a |
| Thermal behaviour under long load | **UNKNOWN** | n/a |

## Storage

| Drive | Free | Total | Notes |
|---|---|---|---|
| G: (project) | ~281 GB | 488 GB | NTFS. All project data, caches, checkpoints go here |
| C: (system) | **~6 GB** | | Nearly full. Nothing must be written here; default pip/HF/torch caches live on C:, so `scripts/activate.ps1` redirects them into `G:\Projects\Tiles\.cache` |
| D: | ~266 GB | | Not used by this project |
| K: | ~53 GB | | External Seagate (likely). Not used |

Physical disks: 1 TB Micron NVMe SSD (internal), 1 TB Seagate BUP Slim (USB). Which volume sits on
which disk was not mapped: **UNKNOWN** whether G: is on the NVMe (it matters for data loading speed).

## Software

| Item | Finding |
|---|---|
| System Python | 3.11.0 (`C:\Users\<user>\AppData\Local\Programs\Python\Python311`). Untouched |
| Project venv | `G:\Projects\Tiles\venv`, Python 3.11.0, created with `python -m venv` (no downloads). Contains only pip 22.3 and setuptools 65.5 |
| ML libraries in venv | **None.** torch, numpy, transformers, tokenizers, sentencepiece, datasets, accelerate, bitsandbytes, safetensors, flash-attn, triton, huggingface-hub, llama-cpp-python, onnxruntime: all not installed |
| ML libraries globally | Also none of the above. pytest 9.1.1 and pydantic 2.13.4 exist globally but are not used (rule: nothing global) |
| git | 2.55.0.windows.3 |
| GitHub CLI `gh` | Not installed |
| Docker | 29.8.0 (Docker Desktop, stopped) |
| WSL2 | Debian distro present (stopped) |
| CMake | 4.4.4 |
| MSVC `cl` | Not on PATH (UNKNOWN whether Visual Studio Build Tools are installed) |
| Node.js | 24.19.0 |
| uv / conda | Not installed |

## Repository state at start

`G:\Projects\Tiles` was **empty** and was **not** a git repository. Phase 0 ran `git init -b main`
(local only, no remote, no commits yet).

## Implications

1. 8 GB VRAM and 15.4 GB RAM are the binding limits (see `compute_feasibility.md`).
   CPU-offloading optimizer state for 1B+ models is not possible with 15 GB RAM.
2. The GPU supports bf16, so fp16 loss-scaling is not required locally.
3. Windows-native training works with PyTorch, but some tooling (flash-attn wheels, Triton,
   `torch.compile` with Inductor, DeepSpeed) is Linux-first. WSL2 is available as a fallback;
   decide in Phase 1 after measuring (see DECISIONS.md D-011).
4. C: is nearly full; every cache must be redirected (done in `scripts/activate.ps1`).

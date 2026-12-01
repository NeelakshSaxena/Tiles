"""Print a JSON snapshot of the machine: OS, Python, CPU, RAM, disk, GPU, libraries, tools.

Read-only: it runs `nvidia-smi` and `git --version` if present and imports nothing
heavy. Anything it cannot measure is reported as "UNKNOWN".

Usage:  venv\\Scripts\\python scripts\\env_report.py [--out logs\\env_report.json]
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

UNKNOWN = "UNKNOWN"
LIBRARIES = [
    "torch", "numpy", "transformers", "tokenizers", "sentencepiece", "datasets",
    "accelerate", "bitsandbytes", "safetensors", "flash-attn", "triton", "pytest",
    "huggingface-hub", "llama-cpp-python", "onnxruntime",
]
TOOLS = ["git", "nvidia-smi", "nvcc", "docker", "wsl", "cmake", "node", "uv", "conda"]


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def ram_gb() -> float | str:
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / 2**30, 1)
        return UNKNOWN
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return UNKNOWN


def gpus() -> list[dict] | str:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits"])
    if not out:
        return UNKNOWN
    result = []
    for line in out.splitlines():
        name, mem, driver, cc = [x.strip() for x in line.split(",")]
        result.append({"name": name, "vram_mib": int(mem), "driver": driver, "compute_capability": cc})
    return result


def cuda_driver_version() -> str:
    out = _run(["nvidia-smi"])
    if out:
        for token in ("CUDA Version:", "CUDA UMD Version:"):
            if token in out:
                return out.split(token)[1].split()[0]
    return UNKNOWN


def libraries() -> dict[str, str]:
    found = {}
    for lib in LIBRARIES:
        try:
            found[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            found[lib] = "not installed"
    return found


def report(project_dir: Path) -> dict:
    disk = shutil.disk_usage(project_dir)
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "in_venv": sys.prefix != sys.base_prefix,
        "cpu": platform.processor() or UNKNOWN,
        "logical_cpus": os.cpu_count() or UNKNOWN,
        "ram_gb": ram_gb(),
        "project_disk_free_gb": round(disk.free / 2**30, 1),
        "project_disk_total_gb": round(disk.total / 2**30, 1),
        "gpus": gpus(),
        "cuda_driver_version": cuda_driver_version(),
        "libraries": libraries(),
        "tools": {t: (shutil.which(t) or "not found") for t in TOOLS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="also write the JSON to this path")
    args = parser.parse_args()
    data = report(Path(__file__).resolve().parent.parent)
    text = json.dumps(data, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

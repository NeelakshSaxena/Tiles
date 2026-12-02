# Activate the project venv and keep every cache/temp file inside this project folder.
# Usage (from the project root, in PowerShell):   . .\scripts\activate.ps1
# If script execution is blocked: powershell -ExecutionPolicy Bypass -NoExit -File .\scripts\activate.ps1

$root = Split-Path -Parent $PSScriptRoot
$cache = Join-Path $root ".cache"

$env:PIP_CACHE_DIR    = Join-Path $cache "pip"
$env:HF_HOME          = Join-Path $cache "huggingface"
$env:TORCH_HOME       = Join-Path $cache "torch"
$env:TRITON_CACHE_DIR = Join-Path $cache "triton"
$env:CUDA_CACHE_PATH  = Join-Path $cache "cuda"
$env:XDG_CACHE_HOME   = $cache
$env:TMP              = Join-Path $cache "tmp"
$env:TEMP             = $env:TMP
$env:PYTHONUTF8       = "1"
$env:PIP_REQUIRE_VIRTUALENV = "true"   # pip refuses to install outside a venv
# No implicit network fetches. transformers 5.x otherwise downloads and executes "hub kernels"
# (third-party code) on model.train(). Downloads are explicit: for one command set
#   $env:HF_HUB_OFFLINE = "0"
$env:HF_HUB_OFFLINE   = "1"
$env:USE_HUB_KERNELS  = "NO"
$env:HF_HUB_DISABLE_TELEMETRY = "1"

foreach ($d in @($env:PIP_CACHE_DIR, $env:HF_HOME, $env:TORCH_HOME, $env:TRITON_CACHE_DIR, $env:CUDA_CACHE_PATH, $env:TMP)) {
    New-Item -ItemType Directory -Force $d | Out-Null
}

. (Join-Path $root "venv\Scripts\Activate.ps1")
Write-Host "Tiles venv active. Caches and temp files -> $cache"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"   # less fragmentation on an 8 GB card

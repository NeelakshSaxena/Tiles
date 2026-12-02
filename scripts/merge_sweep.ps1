# Merge every config in a folder and evaluate each merge on the DEV split, chat and plain prompts.
# Usage: . .\scripts\activate.ps1 ; .\scripts\merge_sweep.ps1 configs\merges
param([string]$ConfigDir = "configs\merges")
foreach ($cfg in Get-ChildItem $ConfigDir -Filter *.toml) {
    $name = $cfg.BaseName
    $out = "models\merges\$name"
    if (-not (Test-Path "$out\model.safetensors")) { python scripts\merge.py $cfg.FullName }
    if (-not (Test-Path "$out\model.safetensors")) { Write-Host "merge failed: $name"; continue }
    python scripts\run_eval.py --model $out --split dev --chat
    python scripts\run_eval.py --model $out --split dev
}


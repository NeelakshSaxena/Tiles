# Phase 2 round 2 + Phase 3 SFT chain (dev split only). Usage: . .\scripts\activate.ps1 ; .\scripts\overnight_chain.ps1
.\scripts\merge_sweep.ps1 configs\merges_r2
foreach ($name in @("sft_math", "sft_tools", "sft_mix")) {
    if (-not (Test-Path "models\sft\$name\model.safetensors")) { python scripts\sft.py "configs\sft\$name.toml" }
    python scripts\run_eval.py --model "models\sft\$name" --split dev --chat
}

# Run the pre-registered harness (dev and test) on the four Qwen2.5-0.5B baselines.
# Usage: . .\scripts\activate.ps1 ; .\scripts\run_baselines.ps1
$runs = @(
    @{ model = "models\Qwen__Qwen2.5-0.5B";               chat = $false },
    @{ model = "models\Qwen__Qwen2.5-0.5B-Instruct";      chat = $true  },
    @{ model = "models\Qwen__Qwen2.5-Coder-0.5B";         chat = $false },
    @{ model = "models\Qwen__Qwen2.5-Coder-0.5B-Instruct"; chat = $true }
)
foreach ($split in @("dev", "test")) {
    foreach ($r in $runs) {
        $args = @("scripts\run_eval.py", "--model", $r.model, "--split", $split)
        if ($r.chat) { $args += "--chat" }
        python @args
    }
}

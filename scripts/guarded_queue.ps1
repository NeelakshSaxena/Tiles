# Run a queue of python commands one at a time, protecting the system drive.
# Before each job and every 10 s while it runs: if C: free space or the Windows commit headroom falls
# below the limits, the running job is stopped and the queue aborts (the swap file on C: grows under
# memory pressure; see DECISIONS D-022). Lines starting with # are skipped.
# Usage: . .\scripts\activate.ps1 ; .\scripts\guarded_queue.ps1 queue.txt logs\queue.log
param([string]$Queue, [string]$Log = "logs\queue.log", [double]$MinCGB = 2.0, [double]$MinCommitGB = 0.3)

function Get-Headroom {
    $os = Get-CimInstance Win32_OperatingSystem
    [pscustomobject]@{ CGB = (Get-PSDrive C).Free / 1GB; CommitGB = $os.FreeVirtualMemory / 1MB }
}

foreach ($line in Get-Content $Queue) {
    $cmd = $line.Trim()
    if (-not $cmd -or $cmd.StartsWith("#")) { continue }
    $h = Get-Headroom
    if ($h.CGB -lt $MinCGB -or $h.CommitGB -lt $MinCommitGB) {
        Add-Content $Log ("ABORT before '{0}': C: {1:N2} GB, commit {2:N2} GB" -f $cmd, $h.CGB, $h.CommitGB); exit 2
    }
    Add-Content $Log ("{0} START {1} (C: {2:N2} GB, commit {3:N2} GB)" -f (Get-Date -Format s), $cmd, $h.CGB, $h.CommitGB)
    $argsList = $cmd -split ' (?=(?:[^"]*"[^"]*")*[^"]*$)' | ForEach-Object { $_.Trim('"') }
    $p = Start-Process -FilePath "python" -ArgumentList $argsList -NoNewWindow -PassThru `
        -RedirectStandardOutput "$Log.stdout" -RedirectStandardError "$Log.stderr"
    while (-not $p.WaitForExit(10000)) {
        $h = Get-Headroom
        if ($h.CGB -lt ($MinCGB / 2) -or $h.CommitGB -lt ($MinCommitGB / 2)) {
            Stop-Process -Id $p.Id -Force
            Add-Content $Log ("ABORT during '{0}': C: {1:N2} GB, commit {2:N2} GB - job stopped" -f $cmd, $h.CGB, $h.CommitGB); exit 3
        }
    }
    $p.WaitForExit()
    Get-Content "$Log.stdout" -ErrorAction SilentlyContinue | Select-Object -Last 3 | Add-Content $Log
    Add-Content $Log ("{0} END exit={1}" -f (Get-Date -Format s), $p.ExitCode)
}
Add-Content $Log "QUEUE DONE"



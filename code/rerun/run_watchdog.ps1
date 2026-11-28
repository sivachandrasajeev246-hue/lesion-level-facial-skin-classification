# Detached watchdog for the GPU queues. On the 4 GB card training sometimes spills into shared GPU memory and epochs
# get 10-30x slower; a restart clears it and every run resumes from last.pt. If a training process is running and its
# queue log has not been written for $STALE minutes (a normal epoch is ~2 min), kill that queue and relaunch it.
Set-Location $PSScriptRoot
$STALE = 6  # 15 was too lax: spilled epochs of 10-15 min each slipped under it
$W = "outputs\logs_watchdog.txt"
$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'
$queues = @(
    @{script = "run_bb_lc_chain.ps1";    log = "outputs\logs_bb_lc_chain.txt";    end = "CHAIN DONE"},
    @{script = "run_test_backbones.ps1"; log = "outputs\logs_test_backbones.txt"; end = "TEST DONE"}
)
"=== WATCHDOG START $(Get-Date)" >> $W
while (-not (Select-String -Path $queues[1].log -Pattern "TEST DONE" -Quiet)) {
    Start-Sleep 120
    $procs = Get-CimInstance Win32_Process
    foreach ($q in $queues) {
        if (Select-String -Path $q.log -Pattern $q.end -Quiet) { continue }
        $parent = $procs | Where-Object { $_.Name -eq "powershell.exe" -and $_.CommandLine -match [regex]::Escape($q.script) }
        if (-not $parent) { continue }
        $kids = $procs | Where-Object { $_.ParentProcessId -in $parent.ProcessId -and $_.Name -eq "python.exe" }
        $train = $kids | Where-Object { $_.CommandLine -match "s12_train|s34_test_backbones" }
        if (-not $train) { continue }
        $age = ((Get-Date) - (Get-Item $q.log).LastWriteTime).TotalMinutes
        if ($age -lt $STALE) { continue }
        "$(Get-Date) $($q.script): log idle $([int]$age) min -> restart" >> $W
        $grand = $procs | Where-Object { $_.ParentProcessId -in $kids.ProcessId }
        Stop-Process -Id (@($grand.ProcessId) + @($kids.ProcessId) + @($parent.ProcessId)) -Force -Confirm:$false -ErrorAction SilentlyContinue
        Start-Sleep 10
        Start-Process powershell.exe -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot $q.script) -WindowStyle Hidden
    }
}
"WATCHDOG DONE $(Get-Date)" >> $W

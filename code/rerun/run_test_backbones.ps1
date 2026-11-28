# Detached: waits for the CV queue (run_bb_lc_chain.ps1) to finish, then trains the pre-registered s34 test
# baselines (8 configs x 3 seeds, resumable) and evaluates them once on the test fold.
Set-Location $PSScriptRoot
$py = "..\..\.venv\Scripts\python.exe"
$L = "outputs\logs_test_backbones.txt"
$env:HF_HUB_OFFLINE = "1"
$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'
"=== WAITING for CV queue $(Get-Date)" >> $L
while (-not (Select-String -Path "outputs\logs_bb_lc_chain.txt" -Pattern "CHAIN DONE" -Quiet)) { Start-Sleep 60 }
"=== TRAIN $(Get-Date)" >> $L
& $py s34_test_backbones.py train *>> $L
"=== EVALUATE $(Get-Date)" >> $L
& $py s34_test_backbones.py evaluate *>> $L
"TEST DONE $(Get-Date)" >> $L

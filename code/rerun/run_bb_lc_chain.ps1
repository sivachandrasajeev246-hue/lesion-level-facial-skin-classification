# Detached GPU queue: backbones + learning curve, then reports. Every run resumes from its checkpoints,
# so re-running this script after a crash or reboot continues where it stopped.
Set-Location $PSScriptRoot
$py = "..\..\.venv\Scripts\python.exe"
$L = "outputs\logs_bb_lc_chain.txt"
$env:HF_HUB_OFFLINE = "1"
$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'  # `>>` in PS 5.1 defaults to UTF-16; the log is UTF-8
"=== DETACHED START $(Get-Date)" >> $L
foreach ($c in "bb_convnext","bb_convnext_nohc","bb_swin","bb_swin_nohc","bb_dinov2","bb_dinov2_nohc",
               "lc_10_hc","lc_10_nohc","lc_25_hc","lc_25_nohc","lc_50_hc","lc_50_nohc") {
    "=== $c $(Get-Date)" >> $L
    & $py s12_train.py $c cv *>> $L
}
& $py s27_screen_sources.py screen_backbones fx_nohc fx_effb0 bb_convnext bb_convnext_nohc bb_swin bb_swin_nohc bb_dinov2 bb_dinov2_nohc *>> $L
& $py s32_learning_curve.py *>> $L
"CHAIN DONE $(Get-Date)" >> $L

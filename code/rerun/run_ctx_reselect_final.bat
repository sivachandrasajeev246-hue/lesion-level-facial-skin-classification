@echo off
rem Visible-window runner for s40 case (b): final training of the re-selected members, one test evaluation, external.
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONUNBUFFERED=1
"..\..\.venv\Scripts\python.exe" s40_ctx_v2_reselect.py final > outputs\logs_ctx_reselect_final.txt 2>&1
"..\..\.venv\Scripts\python.exe" s40_ctx_v2_reselect.py evaluate >> outputs\logs_ctx_reselect_final.txt 2>&1
"..\..\.venv\Scripts\python.exe" s40_ctx_v2_reselect.py external >> outputs\logs_ctx_reselect_final.txt 2>&1
echo FINAL DONE >> outputs\logs_ctx_reselect_final.txt
pause

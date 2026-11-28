@echo off
rem Visible-window runner for s40: v2 CV runs of all context candidates, then member selection (no test fold).
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONUNBUFFERED=1
"..\..\.venv\Scripts\python.exe" s40_ctx_v2_reselect.py cv > outputs\logs_ctx_reselect.txt 2>&1
"..\..\.venv\Scripts\python.exe" s40_ctx_v2_reselect.py select >> outputs\logs_ctx_reselect.txt 2>&1
echo RESELECT DONE >> outputs\logs_ctx_reselect.txt
pause

@echo off
rem Visible-window runner for s46: hybrid context ensemble / hybrid features (CV only; no test fold).
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONUNBUFFERED=1
"..\..\.venv\Scripts\python.exe" s46_hybrid_ctx.py cv > outputs\logs_hybrid_ctx.txt 2>&1
"..\..\.venv\Scripts\python.exe" s46_hybrid_ctx.py compare >> outputs\logs_hybrid_ctx.txt 2>&1
echo HYBRID DONE >> outputs\logs_hybrid_ctx.txt
pause

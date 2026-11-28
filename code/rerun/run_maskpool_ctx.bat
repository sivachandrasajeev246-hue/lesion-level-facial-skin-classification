@echo off
rem Visible-window runner for s43: mask-pooled embeddings in the context ensemble (CV only; no test fold).
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONUNBUFFERED=1
"..\..\.venv\Scripts\python.exe" s43_maskpool_ctx.py cv > outputs\logs_maskpool_ctx.txt 2>&1
"..\..\.venv\Scripts\python.exe" s43_maskpool_ctx.py compare >> outputs\logs_maskpool_ctx.txt 2>&1
echo MASKPOOL DONE >> outputs\logs_maskpool_ctx.txt
pause

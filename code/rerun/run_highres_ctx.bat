@echo off
rem Visible-window runner for s41: 448 px embeddings, CV runs, comparison (CV only; no test fold).
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONUNBUFFERED=1
"..\..\.venv\Scripts\python.exe" s41_highres_ctx.py embed > outputs\logs_highres_ctx.txt 2>&1
"..\..\.venv\Scripts\python.exe" s41_highres_ctx.py cv >> outputs\logs_highres_ctx.txt 2>&1
"..\..\.venv\Scripts\python.exe" s41_highres_ctx.py compare >> outputs\logs_highres_ctx.txt 2>&1
echo HIGHRES DONE >> outputs\logs_highres_ctx.txt
pause

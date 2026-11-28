@echo off
rem Visible-window runner for s44: inner MobileNetV2 models, out-of-fold embeddings, set transformer, compare (CV only).
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONUNBUFFERED=1
"..\..\.venv\Scripts\python.exe" s44_two_stage_ctx.py inner > outputs\logs_two_stage_ctx.txt 2>&1
"..\..\.venv\Scripts\python.exe" s44_two_stage_ctx.py embed >> outputs\logs_two_stage_ctx.txt 2>&1
"..\..\.venv\Scripts\python.exe" s44_two_stage_ctx.py ctx >> outputs\logs_two_stage_ctx.txt 2>&1
"..\..\.venv\Scripts\python.exe" s44_two_stage_ctx.py compare >> outputs\logs_two_stage_ctx.txt 2>&1
echo TWOSTAGE DONE >> outputs\logs_two_stage_ctx.txt
pause

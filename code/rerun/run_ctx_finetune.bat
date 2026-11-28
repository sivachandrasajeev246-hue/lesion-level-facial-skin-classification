@echo off
rem Visible-window runner for s42: end-to-end context MobileNetV2, CV folds 1-4, seed 42 (no test fold), then compare.
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONUNBUFFERED=1
"..\..\.venv\Scripts\python.exe" s42_ctx_finetune.py cv 42 > outputs\logs_ctx_finetune.txt 2>&1
"..\..\.venv\Scripts\python.exe" s42_ctx_finetune.py compare >> outputs\logs_ctx_finetune.txt 2>&1
echo CTXFT DONE >> outputs\logs_ctx_finetune.txt
pause

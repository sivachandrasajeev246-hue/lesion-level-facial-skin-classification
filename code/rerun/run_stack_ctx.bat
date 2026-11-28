@echo off
rem Visible-window runner for s47: equal-weight / stacking / class-offset combination of v2 context models (CV only, CPU).
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
"..\..\.venv\Scripts\python.exe" s47_stack_ctx.py > outputs\logs_stack_ctx.txt 2>&1
echo STACK DONE >> outputs\logs_stack_ctx.txt
pause

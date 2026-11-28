@echo off
rem Visible-window runner for s50 (pre-registered: outputs\results\prereg_explain_e2e.json). Run AFTER the 1280 detector.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set HF_HUB_OFFLINE=1
set PY="..\..\.venv\Scripts\python.exe"
if not exist outputs\results\e2e_test.json %PY% s50_explain.py e2e >> outputs\logs_explain.txt 2>&1 || goto :fail
%PY% s50_explain.py explain >> outputs\logs_explain.txt 2>&1 || goto :fail
%PY% s50_explain.py figures >> outputs\logs_explain.txt 2>&1 || goto :fail
echo EXPLAIN DONE >> outputs\logs_explain.txt
pause
exit /b
:fail
echo EXPLAIN FAILED >> outputs\logs_explain.txt
pause

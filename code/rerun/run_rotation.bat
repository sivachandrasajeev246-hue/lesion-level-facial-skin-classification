@echo off
rem Visible-window runner for s48: pre-registered 5-fold rotation (every photo tested once). Resumable: rerun this file.
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set PYTHONUNBUFFERED=1
set PY="..\..\.venv\Scripts\python.exe"
%PY% s48_rotation.py gwo >> outputs\logs_rotation.txt 2>&1 || goto :fail
%PY% s48_rotation.py ctx >> outputs\logs_rotation.txt 2>&1 || goto :fail
%PY% s48_rotation.py mnv2 >> outputs\logs_rotation.txt 2>&1 || goto :fail
%PY% s48_rotation.py evaluate >> outputs\logs_rotation.txt 2>&1 || goto :fail
echo ROTATION DONE >> outputs\logs_rotation.txt
pause
exit /b
:fail
echo ROTATION FAILED >> outputs\logs_rotation.txt
pause

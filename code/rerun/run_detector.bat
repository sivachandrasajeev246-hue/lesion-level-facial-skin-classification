@echo off
rem Visible-window runner for s49: lesion detector for the demo app (CV folds 1-3 train, fold 4 val; test fold 0 unused).
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY="..\..\.venv\Scripts\python.exe"
%PY% s49_detector.py train >> outputs\logs_detector.txt 2>&1 || goto :fail
%PY% s49_detector.py val >> outputs\logs_detector.txt 2>&1 || goto :fail
echo DETECTOR DONE >> outputs\logs_detector.txt
pause
exit /b
:fail
echo DETECTOR FAILED >> outputs\logs_detector.txt
pause

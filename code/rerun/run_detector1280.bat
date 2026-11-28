@echo off
rem Visible-window runner: s49 detector at 1280 px (tiny lesions). CV folds 1-3 train, fold 4 val; test fold 0 unused.
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
set PY="..\..\.venv\Scripts\python.exe"
%PY% s49_detector.py val 640 >> outputs\logs_detector1280.txt 2>&1
%PY% s49_detector.py train 1280 >> outputs\logs_detector1280.txt 2>&1 || goto :fail
%PY% s49_detector.py val 1280 >> outputs\logs_detector1280.txt 2>&1 || goto :fail
echo DETECTOR1280 DONE >> outputs\logs_detector1280.txt
pause
exit /b
:fail
echo DETECTOR1280 FAILED >> outputs\logs_detector1280.txt
pause

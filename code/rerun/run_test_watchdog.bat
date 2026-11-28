@echo off
rem Visible-window runner for the s34 test runs (replaces run_test_backbones.ps1 + run_watchdog.ps1).
cd /d "%~dp0"
"..\..\.venv\Scripts\python.exe" s36_run_test_watchdog.py
pause

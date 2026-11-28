@echo off
rem Starts the facial lesion demo app. Open http://localhost:8501 in your browser. Close this window to stop it.
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
"..\.venv\Scripts\streamlit.exe" run streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
pause

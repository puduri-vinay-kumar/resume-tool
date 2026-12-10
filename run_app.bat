@echo off
rem One-click launcher: starts the Resume Tool and opens it in the browser.
cd /d "%~dp0"
title Resume Tool - keep this window open

if not exist ".venv\Scripts\python.exe" (
    echo The .venv folder was not found. Do the first-time setup first:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting the Resume Tool... Close this window or press Ctrl+C to stop it.
".venv\Scripts\python.exe" -m streamlit run app.py
pause

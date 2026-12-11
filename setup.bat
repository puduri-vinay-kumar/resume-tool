@echo off
rem First-time setup: installs what the tool needs and puts a "Resume Tool" shortcut on the desktop.
cd /d "%~dp0"
title Resume Tool - setup

set "PY="
py -3.12 -c "pass" >nul 2>&1 && set "PY=py -3.12"
if not defined PY py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1 && set "PY=python"
if not defined PY (
    echo Python was not found.
    echo Install Python 3.12 from https://www.python.org/downloads/
    echo Tick "Add python.exe to PATH" while installing, then double-click setup.bat again.
    pause
    exit /b 1
)

echo Installing the Resume Tool. This takes a few minutes and needs internet.
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install "rapidocr-onnxruntime>=1.4"
if errorlevel 1 echo NOTE: the scanned-PDF reader could not be installed. Everything else works.

rem Settings file for the keys. An existing one is never replaced.
if not exist ".streamlit" mkdir ".streamlit"
if not exist ".streamlit\secrets.toml" if exist "secrets.toml" move "secrets.toml" ".streamlit\secrets.toml" >nul
if not exist ".streamlit\secrets.toml" copy "secrets.toml.example" ".streamlit\secrets.toml" >nul
rem Placement sheet key, if it was put in this folder.
if exist "sheet-key.json" (
    if not exist "%USERPROFILE%\.resume-tool" mkdir "%USERPROFILE%\.resume-tool"
    move /y "sheet-key.json" "%USERPROFILE%\.resume-tool\sheet-key.json" >nul
)
rem Stops Streamlit asking for an email address on the first start.
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
    > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
    >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

if not defined RESUME_TOOL_NO_SHORTCUT powershell -NoProfile -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'Resume Tool.lnk')); $s.TargetPath = Join-Path (Get-Location).Path 'run_app.bat'; $s.WorkingDirectory = (Get-Location).Path; $s.Save()"

echo.
echo Setup finished. Double-click "Resume Tool" on your desktop to start.
pause
exit /b 0

:failed
echo.
echo Setup did not finish. Check your internet connection and run setup.bat again.
echo If it still fails, send a screenshot of this window to whoever shared the tool.
pause
exit /b 1

@echo off
rem Double-click me. First run: installs everything and asks 2 questions. Next runs: just starts the bot.
chcp 65001 >nul
set PYTHONUTF8=1
title Public Assistant
cd /d "%~dp0"

set "PYCMD="
where py >nul 2>nul && py -3 -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul && set "PYCMD=py -3"
if not defined PYCMD (
    where python >nul 2>nul && python -c "import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul && set "PYCMD=python"
)
if not defined PYCMD (
    where winget >nul 2>nul && (
        echo Python 3.10 or newer was not found. Installing Python 3.12 with winget, about 100 MB, one time.
        echo Python не найден. Ставлю Python 3.12 через winget, около 100 МБ, один раз.
        winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
        if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PYCMD="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    )
)

if not defined PYCMD (
    echo.
    echo Python 3.10 or newer was not found / Python 3.10+ не найден.
    echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then run START.bat again.
    echo Установи с python.org, поставь галочку "Add python.exe to PATH" и запусти START.bat снова.
    echo.
    pause
    exit /b 1
)

%PYCMD% setup_wizard.py %*
if errorlevel 1 (
    echo.
    pause
)

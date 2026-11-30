@echo off
rem Supervisor: runs the assistant and restarts it if it crashes (e.g. no network right after login).
rem Exit codes: 0 = stopped normally, 2 = config error (no token / owner), 3 = already running -> do not restart.
chcp 65001 >nul
title Public Assistant Bot
cd /d "%~dp0"

set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" (
    echo venv not found: %PY%
    pause
    exit /b 1
)
if not exist "logs" mkdir "logs"

:loop
"%PY%" -m assistant.main
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" exit /b 0
if "%RC%"=="2" (
    pause
    exit /b 2
)
if "%RC%"=="3" exit /b 0
echo [%date% %time%] assistant exited with code %RC%, restarting in 20 s>>"logs\supervisor.log"
ping -n 21 127.0.0.1 >nul
goto loop

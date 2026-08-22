@echo off
REM =============================================================================
REM Aegis Voice - Windows batch launcher (fallback if PowerShell is restricted)
REM Usage:
REM   scripts\run_dev.bat           - boot uvicorn + auto-reload
REM   scripts\run_dev.bat tests     - run pytest
REM =============================================================================

setlocal enabledelayedexpansion
cd /d "%~dp0\.."

echo [Aegis] project root: %CD%

REM --- 1. Verify .env exists ---
if not exist ".env" (
    echo [!] No .env file found. Copying .env.example -^> .env
    copy ".env.example" ".env" >nul
    echo     Edit .env to add your OPENROUTER_API_KEY and RIME_API_KEY.
)

REM --- 2. Verify venv ---
if not exist ".venv\Scripts\python.exe" (
    echo [*] Creating Python venv at .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [!] Failed to create venv. Make sure Python 3.11+ is installed and on PATH.
        exit /b 1
    )
    call .venv\Scripts\python.exe -m pip install --upgrade pip
    call .venv\Scripts\python.exe -m pip install -r requirements.txt
)

REM --- 3. Branch on action ---
set "ACTION=%1"
if "%ACTION%"=="" set "ACTION=serve"

if /i "%ACTION%"=="serve" (
    echo [*] Starting Aegis Voice on http://localhost:8000
    call .venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
    goto :eof
)

if /i "%ACTION%"=="tests" goto :tests
if /i "%ACTION%"=="test" goto :tests
if /i "%ACTION%"=="pytest" goto :tests
if /i "%ACTION%"=="seed" goto :seed

echo Usage: scripts\run_dev.bat {serve^|tests^|seed}
exit /b 1

:tests
echo [*] Running pytest...
call .venv\Scripts\python.exe -m pytest -v %2 %3 %4 %5
goto :eof

:seed
echo [*] Seeding Qdrant...
call .venv\Scripts\python.exe -c "import asyncio; from app.services.qdrant_service import get_qdrant; asyncio.run(get_qdrant()); print('Seeding complete.')"
goto :eof

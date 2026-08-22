# =============================================================================
# Aegis Voice - Windows PowerShell launcher
# =============================================================================
# Usage:
#   .\scripts\run_dev.ps1           # boot uvicorn + auto-reload
#   .\scripts\run_dev.ps1 tests     # run pytest
#   .\scripts\run_dev.ps1 seed      # just seed Qdrant then exit
# =============================================================================

param(
    [Parameter(Position=0)]
    [ValidateSet("serve", "tests", "seed", "test", "pytest")]
    [string]$Action = "serve"
)

$ErrorActionPreference = "Stop"

# Move to the project root (parent of the scripts/ dir)
$ProjectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $ProjectRoot

Write-Host "Aegis Voice - project root: $ProjectRoot" -ForegroundColor Cyan

# --- 1. Verify .env exists ---
if (-not (Test-Path ".env")) {
    Write-Host "[!] No .env file found. Copying .env.example -> .env" -ForegroundColor Yellow
    Copy-Item ".env.example" ".env"
    Write-Host "    Edit .env to add your OPENROUTER_API_KEY and RIME_API_KEY." -ForegroundColor Yellow
}

# --- 2. Verify venv ---
if (-not (Test-Path ".venv")) {
    Write-Host "[*] Creating Python venv at .venv ..." -ForegroundColor Cyan
    try {
        python -m venv .venv
    } catch {
        Write-Host "[!] Failed to create venv. Make sure Python 3.11+ is installed and on PATH." -ForegroundColor Red
        exit 1
    }
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip
    & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
} else {
    # Ensure pip is up to date even if venv exists
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip --quiet 2>$null
}

# --- 3. Branch on action ---
switch ($Action) {
    { $_ -in @("serve") } {
        Write-Host "[*] Starting Aegis Voice on http://localhost:8000" -ForegroundColor Green
        & .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
    }
    { $_ -in @("tests", "test", "pytest") } {
        Write-Host "[*] Running pytest..." -ForegroundColor Green
        & .\.venv\Scripts\python.exe -m pytest -v $args
    }
    { $_ -in @("seed") } {
        Write-Host "[*] Seeding Qdrant..." -ForegroundColor Green
        & .\.venv\Scripts\python.exe -c @"
import asyncio
from app.services.qdrant_service import get_qdrant
asyncio.run(get_qdrant())
print('Seeding complete.')
"@
    }
}

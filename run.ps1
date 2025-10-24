# MinerU Enhanced Quick Start Script
# PowerShell script to run the application

param(
    [switch]$test,
    [switch]$help
)

# Colors
$green = "Green"
$yellow = "Yellow"
$red = "Red"
$cyan = "Cyan"

if ($help) {
    Write-Host ""
    Write-Host "MinerU Enhanced - Quick Start Script" -ForegroundColor $cyan
    Write-Host "=" * 70
    Write-Host ""
    Write-Host "Usage:" -ForegroundColor $yellow
    Write-Host "  .\run.ps1          - Start the application (Streamlit UI)"
    Write-Host "  .\run.ps1 -test    - Run startup tests only"
    Write-Host "  .\run.ps1 -help    - Show this help message"
    Write-Host ""
    Write-Host "Prerequisites:" -ForegroundColor $yellow
    Write-Host "  1. Conda environment 'geminer' activated"
    Write-Host "  2. .env file configured with GEMINI_API_KEY"
    Write-Host "  3. All dependencies installed (pip install -r requirements.txt)"
    Write-Host ""
    exit 0
}

Write-Host ""
Write-Host "=" * 70 -ForegroundColor $cyan
Write-Host "  MinerU Enhanced - Startup" -ForegroundColor $green
Write-Host "=" * 70 -ForegroundColor $cyan
Write-Host ""

# Check if in correct conda environment
$conda_env = $env:CONDA_DEFAULT_ENV
if ($conda_env -ne "geminer") {
    Write-Host "[Warning] Not in 'geminer' conda environment" -ForegroundColor $yellow
    Write-Host "          Current environment: $conda_env" -ForegroundColor $yellow
    Write-Host "          Run: conda activate geminer" -ForegroundColor $yellow
    Write-Host ""
}

# Check if .env exists
if (-not (Test-Path ".env")) {
    Write-Host "[Error] .env file not found!" -ForegroundColor $red
    Write-Host "        Please copy .env.example to .env and configure your API key" -ForegroundColor $red
    Write-Host ""
    Write-Host "Quick fix:" -ForegroundColor $yellow
    Write-Host "  Copy-Item .env.example .env" -ForegroundColor $cyan
    Write-Host "  # Then edit .env and add your GEMINI_API_KEY" -ForegroundColor $cyan
    Write-Host ""
    exit 1
}

if ($test) {
    Write-Host "[Mode] Running startup tests..." -ForegroundColor $cyan
    Write-Host ""
    python test_startup.py
    exit $LASTEXITCODE
}

# Normal startup
Write-Host "[Starting] MinerU Enhanced..." -ForegroundColor $cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop" -ForegroundColor $yellow
Write-Host ""

try {
    python main.py
}
catch {
    Write-Host ""
    Write-Host "[Error] Failed to start application" -ForegroundColor $red
    Write-Host $_.Exception.Message -ForegroundColor $red
    exit 1
}


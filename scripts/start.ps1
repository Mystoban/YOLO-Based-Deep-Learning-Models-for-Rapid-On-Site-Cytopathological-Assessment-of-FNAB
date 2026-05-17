# Start backend + frontend dev servers (Windows)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent

if (-not (Test-Path "$Root\.venv\Scripts\python.exe")) {
    Write-Host "Virtual environment not found. Run setup first:" -ForegroundColor Yellow
    Write-Host "  .\scripts\setup.ps1"
    exit 1
}

if (-not (Test-Path "$Root\frontend\node_modules")) {
    Write-Host "Frontend not installed. Run setup first:" -ForegroundColor Yellow
    Write-Host "  .\scripts\setup.ps1"
    exit 1
}

Write-Host "Starting Thesis app..."
Write-Host "  Backend:  http://127.0.0.1:5000"
Write-Host "  Frontend: http://localhost:5173"
Write-Host "Press Ctrl+C in each window to stop.`n"

Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$Root'; .\.venv\Scripts\Activate.ps1; python run.py"
)

Start-Sleep -Seconds 2

Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$Root\frontend'; npm run dev"
)

Write-Host "Servers launched in separate windows."

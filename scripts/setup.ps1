# One-time setup for Thesis web app (Windows)
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

Write-Host "`n=== Thesis setup ===" -ForegroundColor Cyan

function Require-Command($Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "Required command not found: $Name. Install it and re-run setup."
    }
}

Require-Command python
Require-Command npm
Require-Command git

$pyVersion = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
Write-Host "Python $pyVersion"

if ([version]$pyVersion -lt [version]"3.10") {
    throw "Python 3.10+ required (https://www.python.org/downloads/)"
}

python "$Root\scripts\ensure_yolov5.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$cluster = Join-Path $Root "yolov5\finetuned_checkpoints\yolov5m_cluster.onnx"
$cell = Join-Path $Root "yolov5\finetuned_checkpoints\yolov5m_cell.onnx"
if (-not (Test-Path $cluster) -or -not (Test-Path $cell)) {
    Write-Host "`nWARNING: ONNX weights missing." -ForegroundColor Yellow
    Write-Host "  Place these files in yolov5\finetuned_checkpoints\:"
    Write-Host "    yolov5m_cluster.onnx"
    Write-Host "    yolov5m_cell.onnx"
    Write-Host "  (Copy from your thesis assets or use Git LFS if the repo uses it.)`n"
}

if (-not (Test-Path "$Root\.venv\Scripts\python.exe")) {
    Write-Host "`nCreating Python virtual environment..."
    python -m venv .venv
}

Write-Host "`nInstalling Python dependencies (this may take several minutes)..."
& "$Root\.venv\Scripts\python.exe" -m pip install --upgrade pip
& "$Root\.venv\Scripts\pip.exe" install -r requirements.txt
& "$Root\.venv\Scripts\pip.exe" install -r yolov5\requirements.txt

Write-Host "`nInstalling frontend dependencies..."
Set-Location "$Root\frontend"
npm install
Set-Location $Root

Write-Host "`nRunning environment check..."
& "$Root\.venv\Scripts\python.exe" "$Root\scripts\check_environment.py"
$code = $LASTEXITCODE

if ($code -eq 0) {
    Write-Host "`nSetup complete. Start the app with:" -ForegroundColor Green
    Write-Host "  .\scripts\start.ps1`n"
} else {
    Write-Host "`nSetup finished with warnings — fix failed checks above.`n" -ForegroundColor Yellow
}
exit $code

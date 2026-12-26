$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:HF_HOME = Join-Path $PSScriptRoot ".cache\huggingface"
$env:TORCH_HOME = Join-Path $PSScriptRoot ".cache\torch"

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Chua tim thay .venv. Hay chay .\setup.ps1 truoc." -ForegroundColor Red
    exit 1
}

Write-Host "Khoi dong Group 8 Multi-Model VTON Demo tai http://127.0.0.1:8000 ..." -ForegroundColor Cyan
& $py main.py --host 127.0.0.1 --port 8000

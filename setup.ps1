param(
    [string]$PythonExe = "python",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu124",
    [switch]$SkipDownload
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot ".cache\pip"
$env:HF_HOME = Join-Path $PSScriptRoot ".cache\huggingface"
$env:TORCH_HOME = Join-Path $PSScriptRoot ".cache\torch"

New-Item -ItemType Directory -Force -Path ".cache\pip", ".cache\huggingface", ".cache\torch", "checkpoints", "models", "outputs" | Out-Null

Write-Host "=== [1/5] Tao moi truong ao (.venv) ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $PythonExe -m venv .venv
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

Write-Host "=== [2/5] Cai dat PyTorch CUDA (cu124) ===" -ForegroundColor Cyan
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url $TorchIndexUrl

Write-Host "=== [3/5] Cai dat thu vien trong requirements.txt ===" -ForegroundColor Cyan
& $py -m pip install -r requirements.txt

Write-Host "=== [4/5] Clone & patch vendor repos (GP-VTON + FASHN v1.5) ===" -ForegroundColor Cyan
& $py scripts\setup_vendor.py
& $py -m pip install --no-deps -e vendor\fashn-vton-1.5
& $py -m pip install --no-deps fashn-human-parser==0.1.1

if (-not $SkipDownload) {
    Write-Host "=== [5/5] Tai & kiem tra SHA-256 cac base weights (Hugging Face) ===" -ForegroundColor Cyan
    & $py scripts\download_models.py
} else {
    Write-Host "=== [5/5] Bo qua buoc tai base weights (-SkipDownload) ===" -ForegroundColor Yellow
}

Write-Host "`n=== Kiem tra trang thai he thong & checkpoint ===" -ForegroundColor Green
& $py -c "import json, torch; from app.config import check_all_assets, GPVTON_CKPT_ROOT, CATVTON_RUNS_ROOT, FASHN_ADAPTER_ROOT; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('GP-VTON ckpt:', GPVTON_CKPT_ROOT); print('CatVTON runs:', CATVTON_RUNS_ROOT); print('FASHN adapter:', FASHN_ADAPTER_ROOT); print(json.dumps(check_all_assets(), indent=2))"
Write-Host "`nCai dat hoan tat! Dat 3 bo checkpoint vao thu muc checkpoints\ (xem README.md) roi chay .\run_demo.ps1" -ForegroundColor Cyan

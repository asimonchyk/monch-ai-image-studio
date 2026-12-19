# Local AI Image Studio - installer for Windows (PowerShell).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\install.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$py = Get-Command py -ErrorAction SilentlyContinue
$Python = "python"
if ($py) {
  foreach ($v in "3.15", "3.14", "3.13", "3.12") {
    & py "-$v" -c "pass" 2>$null
    if ($LASTEXITCODE -eq 0) { $Python = "py -$v"; break }
  }
}
Invoke-Expression "$Python -c `"import sys; assert sys.version_info >= (3, 12), 'Python 3.12+ required (3.15 recommended)'`""

$Index = $env:TORCH_INDEX
if (-not $Index) {
  $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
  if ($smi) {
    $cap = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1)
    $drv = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader | Select-Object -First 1)
    Write-Host "Detected NVIDIA GPU, compute capability $cap, driver $drv"
    # CUDA 13 (latest PyTorch) needs Turing or newer (compute 7.5+) and driver 580+.
    if ([double]$cap -ge 7.5 -and [int]($drv.Split('.')[0]) -ge 580) { $Index = "https://download.pytorch.org/whl/cu132" }
    else { $Index = "https://download.pytorch.org/whl/cu126" }
  } else {
    Write-Host "No NVIDIA GPU detected: installing the CPU build of PyTorch."
    $Index = "https://download.pytorch.org/whl/cpu"
  }
}

Set-Location "$Root\backend"
if (-not (Test-Path .venv)) { Invoke-Expression "$Python -m venv .venv" }
$VPy = "$Root\backend\.venv\Scripts\python.exe"
& $VPy -m pip install --upgrade pip wheel
& $VPy -m pip install torch torchvision --index-url $Index
& $VPy -m pip install -r requirements.txt -r requirements-dev.txt

Set-Location "$Root\frontend"
if (Get-Command npm -ErrorAction SilentlyContinue) {
  npm install --no-audit --no-fund
  npm run build
} else {
  Write-Warning "npm not found: install Node.js 24+ and run 'npm install; npm run build' in frontend\"
}

New-Item -ItemType Directory -Force -Path "$Root\data\models\inbox" | Out-Null
& $VPy "$Root\scripts\check_gpu.py"
Write-Host "`nInstalled. Start with: scripts\start.ps1  then open http://127.0.0.1:7860"

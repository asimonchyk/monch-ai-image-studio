$Root = Split-Path -Parent $PSScriptRoot
if (-not $env:STUDIO_DATA_DIR) { $env:STUDIO_DATA_DIR = "$Root\data" }
if ((Test-Path "$Root\config.yaml") -and -not $env:STUDIO_CONFIG) { $env:STUDIO_CONFIG = "$Root\config.yaml" }
Set-Location "$Root\backend"
& "$Root\backend\.venv\Scripts\python.exe" -m app.main

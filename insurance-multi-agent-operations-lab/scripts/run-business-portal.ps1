# FMI Business Operations Portal on http://localhost:8510
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run-business-portal.ps1 [-Db var\opslab.db]
param([string]$Db = "")
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if ($Db) { & $python -m ops_lab.portals business --db $Db } else { & $python -m ops_lab.portals business }

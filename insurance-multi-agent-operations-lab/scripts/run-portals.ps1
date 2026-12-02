# Both FMI portals, sharing one workflow database:
#   Business Operations  http://localhost:8510
#   Risk & Compliance    http://localhost:8511
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run-portals.ps1 [-Db var\opslab.db]
# Ctrl+C in this window stops both.
param([string]$Db = "")
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if ($Db) { & $python -m ops_lab.portals both --db $Db } else { & $python -m ops_lab.portals both }

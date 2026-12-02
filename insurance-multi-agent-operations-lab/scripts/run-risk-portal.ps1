# FMI Risk & Compliance Portal on http://localhost:8511
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run-risk-portal.ps1 [-Db var\opslab.db]
param([string]$Db = "")
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if ($Db) { & $python -m ops_lab.portals risk --db $Db } else { & $python -m ops_lab.portals risk }

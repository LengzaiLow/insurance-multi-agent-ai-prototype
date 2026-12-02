# The FMI AI Operations Centre gateway for Hermes3D (read-only monitoring of all three agents):
#   http://127.0.0.1:7780   (Hermes3D: Backend "Custom backend", Upstream URL http://127.0.0.1:7780)
# Claims Review chat is forwarded to the existing Claims Adapter (http://127.0.0.1:7770) if it runs.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run-gateway.ps1 [-Db var\opslab.db] [-NoClaims]
# Ctrl+C stops it.
param([string]$Db = "", [switch]$NoClaims)
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$arguments = @("-m", "ops_lab.gateway")
if ($Db) { $arguments += @("--db", $Db) }
if ($NoClaims) { $arguments += @("--claims-adapter", "off") }
& $python @arguments

# Starts the read-only claims report viewer on http://localhost:8502 (bound to 127.0.0.1 only).
#
# Uses this repository's .venv by default (see README "Setup"). Override with -Python or the
# CLAIMS_ADAPTER_PYTHON environment variable.
param([string]$Python = $env:CLAIMS_ADAPTER_PYTHON, [int]$Port = 8502)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Python) { $Python = Join-Path $here ".venv\Scripts\python.exe" }
if (-not (Test-Path $Python)) {
    throw "Python not found at '$Python'. Create the virtual environment first (README, Setup), or pass -Python <path>."
}
# Run from this folder so Streamlit reads .streamlit\config.toml (the viewer's theme); the caller's
# location is restored afterwards.
Push-Location $here
try {
    & $Python -m streamlit run (Join-Path $here "report_viewer.py") `
        --server.port $Port --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
} finally {
    Pop-Location
}

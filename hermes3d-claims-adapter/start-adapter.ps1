# Starts the Claims Review Agent adapter for Hermes3D on http://127.0.0.1:7770 (localhost only).
#
# Uses this repository's .venv by default (see README "Setup"). Override with -Python or the
# CLAIMS_ADAPTER_PYTHON environment variable. Extra arguments are passed to adapter.py,
# e.g.  .\start-adapter.ps1 --port 7771
param([string]$Python = $env:CLAIMS_ADAPTER_PYTHON)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Python) { $Python = Join-Path $here ".venv\Scripts\python.exe" }
if (-not (Test-Path $Python)) {
    throw "Python not found at '$Python'. Create the virtual environment first (README, Setup), or pass -Python <path>."
}
& $Python -c "import claims_assistant" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "claims_assistant is not installed in '$Python'. Run: & '$Python' -m pip install -e <path-to-claims-assistant-clone>"
}
& $Python (Join-Path $here "adapter.py") @args

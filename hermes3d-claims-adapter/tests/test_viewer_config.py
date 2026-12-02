"""The report viewer listens on this machine only (independent UI audit, finding L6)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_started_from_the_viewer_folder_binds_to_localhost():
    # `streamlit config show` prints the configuration Streamlit would use when started from this folder,
    # including .streamlit/config.toml, so this checks the effective value rather than the file's text.
    shown = subprocess.run([sys.executable, "-m", "streamlit", "config", "show"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", timeout=120, check=True).stdout
    server = shown.split("[server]", 1)[1].split("\n[", 1)[0]
    assert re.search(r'^address = "127\.0\.0\.1"$', server, re.MULTILINE), "server.address is not 127.0.0.1"


def test_the_start_script_binds_to_localhost_too():
    script = (ROOT / "start-viewer.ps1").read_text(encoding="utf-8")
    assert "--server.address 127.0.0.1" in script and "Push-Location $here" in script

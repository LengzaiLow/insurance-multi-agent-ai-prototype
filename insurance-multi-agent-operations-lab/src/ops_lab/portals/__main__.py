"""Launch the portals:  python -m ops_lab.portals [business|risk|both] [--db PATH] [--business-port N] [--risk-port N]

Both portals use the same workflow database: ``--db`` if given, otherwise ``OPSLAB_DB_PATH``,
otherwise ``var/opslab.db``. They listen on 127.0.0.1 only, and Streamlit's usage statistics
are switched off.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from ops_lab.config import PROJECT_ROOT, Settings
from ops_lab.portals.theme import ACCENTS

HERE = Path(__file__).resolve().parent
PORTALS = {"business": (HERE / "business_app.py", 8510), "risk": (HERE / "risk_app.py", 8511)}


def streamlit_command(portal: str, port: int | None = None) -> list[str]:
    script, default_port = PORTALS[portal]
    return [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port or default_port),
            "--server.address", "127.0.0.1", "--server.headless", "true", "--browser.gatherUsageStats", "false",
            "--server.fileWatcherType", "none", "--theme.primaryColor", ACCENTS[portal]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ops_lab.portals", description=__doc__.split("\n")[0])
    parser.add_argument("portal", choices=("business", "risk", "both"), nargs="?", default="both")
    parser.add_argument("--db", default=None, help="workflow database shared by both portals")
    parser.add_argument("--business-port", type=int, default=None, help="default 8510")
    parser.add_argument("--risk-port", type=int, default=None, help="default 8511")
    args = parser.parse_args(argv)
    ports = {"business": args.business_port or PORTALS["business"][1], "risk": args.risk_port or PORTALS["risk"][1]}
    env = dict(os.environ)
    if args.db:
        env["OPSLAB_DB_PATH"] = str(Path(args.db).resolve())
    db = Settings.from_env(env).db_path
    names = ("business", "risk") if args.portal == "both" else (args.portal,)
    print(f"Workflow database: {db}")
    for name in names:
        print(f"{name} portal: http://localhost:{ports[name]}")
    print("Identity in the portals is simulated (fictional staff); it is not authentication. Ctrl+C stops.")
    processes = [subprocess.Popen(streamlit_command(name, ports[name]), cwd=str(PROJECT_ROOT), env=env) for name in names]
    try:
        return max(p.wait() for p in processes)
    except KeyboardInterrupt:
        for p in processes:
            p.terminate()
        return 130


if __name__ == "__main__":
    sys.exit(main())

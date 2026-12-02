"""Run the FMI AI Operations Centre gateway:  python -m ops_lab.gateway [--port 7780] [--db PATH]

Connect Hermes3D to it: Backend "Custom backend", Upstream URL http://127.0.0.1:7780.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ops_lab.config import Settings
from ops_lab.gateway.config import GatewaySettings
from ops_lab.gateway.server import Gateway, make_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ops_lab.gateway", description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=None, help="default 7780 (or OPSLAB_GATEWAY_PORT)")
    parser.add_argument("--db", default=None, help="workflow database (default: OPSLAB_DB_PATH or var/opslab.db)")
    parser.add_argument("--claims-adapter", default=None, metavar="URL",
                        help="existing Claims Adapter (default http://127.0.0.1:7770); 'off' to disable")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per adapter/Ollama probe is noise
    settings = Settings.from_env()
    if args.db:
        settings = settings.model_copy(update={"db_path": Path(args.db).resolve()})
    config = GatewaySettings.from_env()
    updates: dict = {}
    if args.port:
        updates["port"] = args.port
    if args.claims_adapter is not None:
        updates["claims_adapter_url"] = None if args.claims_adapter.lower() in ("off", "none", "") else args.claims_adapter
    if updates:
        config = GatewaySettings(**{**config.model_dump(), **updates})
    gateway = Gateway(settings, config)
    server = make_server(gateway)
    print(f"FMI AI Operations Centre gateway on http://127.0.0.1:{config.port} (read-only)")
    print(f"  workflow database: {settings.db_path}")
    print(f"  claims adapter:    {config.claims_adapter_url or 'not configured'}")
    print(f"  Hermes3D: Backend 'Custom backend', Upstream URL http://127.0.0.1:{config.port}. Ctrl+C stops.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

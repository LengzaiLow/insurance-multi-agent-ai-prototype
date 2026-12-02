"""``opslab`` entry point: parse, dispatch, and turn every error into an understandable message.

Exit codes: 0 success; 1 refused, failed verification, not found or cancelled; 2 input,
configuration or environment problem (nothing was attempted); 130 interrupted.

Error output follows the audit-log rule. Messages from our own code (``ControlledError``)
are shown. Any other exception is shown by type name only, because its text could contain
model output or document text.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ops_lab.app import LabApp
from ops_lab.app.access import AccessRefusedError
from ops_lab.app.context import ModelCheck, PortsFactory
from ops_lab.app.errors import AppError, InputError, ModelUnavailableError, NotFoundError, RunnerBusyError
from ops_lab.app.explain import explain
from ops_lab.cli.commands import HANDLERS, NEEDS_DATABASE, Context
from ops_lab.cli.parser import build_parser
from ops_lab.cli.render import Console
from ops_lab.config import ConfigError, Settings
from ops_lab.errors import ControlledError
from ops_lab.knowledge.loader import KnowledgeDataError
from ops_lab.llm import check_ollama
from ops_lab.staff import StaffDirectoryError
from ops_lab.workflows import ApprovalRefused, IntegrityViolation, Refusal

OK, REFUSED, PROBLEM, INTERRUPTED = 0, 1, 2, 130
logger = logging.getLogger("ops_lab.cli")


@dataclass
class CliEnvironment:
    """What the CLI needs from the outside world. Tests replace parts of it."""

    settings: Settings | None = None
    ports_factory: PortsFactory | None = None
    llm_check: ModelCheck | None = None
    clock: Callable[[], datetime] | None = None
    input_fn: Callable[[str], str] = input
    is_interactive: Callable[[], bool] = lambda: sys.stdin is not None and sys.stdin.isatty()
    sleep: Callable[[float], None] = time.sleep
    console: Console | None = None


def _configure_logging(level: str, command: str | None) -> None:
    package = logging.getLogger("ops_lab")
    if not any(getattr(h, "_opslab", False) for h in package.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        handler._opslab = True  # type: ignore[attr-defined]
        package.addHandler(handler)
    package.setLevel(level)
    # During a run the progress lines already report each failed attempt; don't print it twice.
    engine_level = logging.ERROR if command in ("run", "submit", "retry", "resubmit") and level == "WARNING" else level
    logging.getLogger("ops_lab.workflows.engine").setLevel(engine_level)


def _refused(console: Console, code: str, message: str, *, recorded: str | None) -> None:
    e = explain(code)
    console.error(f"REFUSED ({code}): {message}")
    console.wrap(f"Rule: {e.rule}", indent=2, hang=6, to_err=True)
    console.wrap(f"Why:  {e.why}", indent=2, hang=6, to_err=True)
    console.wrap(f"Next: {e.next_step}", indent=2, hang=6, to_err=True)
    if recorded:
        console.wrap(f"This refusal was recorded in the audit log ({recorded}).", indent=2, to_err=True)


def _problem(console: Console, label: str, error: AppError | ControlledError) -> None:
    console.error(f"{label}: {getattr(error, 'message', None) or error}")
    hint = getattr(error, "hint", None)
    if hint:
        console.wrap(f"Hint: {hint}", indent=2, hang=6, to_err=True)


def main(argv: list[str] | None = None, env: CliEnvironment | None = None) -> int:
    env = env or CliEnvironment()
    console = env.console or Console()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help (0) or a usage error (2): argparse has already printed it
        return int(exc.code or 0)
    if args.command is None:
        parser.print_help()
        return OK
    try:
        settings = env.settings or Settings.from_env()
    except ConfigError as exc:
        console.error(f"CONFIGURATION PROBLEM: {exc}")
        return PROBLEM
    _configure_logging(settings.log_level, args.command)
    db_path = Path(args.db).resolve() if args.db else settings.db_path
    needs_db = args.command in NEEDS_DATABASE or (args.command == "citation" and args.workflow)
    if needs_db and not db_path.exists():
        console.error(f"No workflow database at {db_path} yet.")
        console.wrap("Submit a proposal first (opslab submit <file> --as <STF-ID>), or point --db at an existing "
                     "database.", indent=2, to_err=True)
        return REFUSED

    def open_app() -> LabApp:
        return LabApp.open(settings, db_path=db_path, clock=env.clock, ports_factory=env.ports_factory,
                           llm_check=env.llm_check)

    ctx = Context(console=console, settings=settings, open_app=open_app, llm_check=env.llm_check or check_ollama,
                  input_fn=env.input_fn, is_interactive=env.is_interactive, sleep=env.sleep)
    try:
        return HANDLERS[args.command](ctx, args)
    except Refusal as refusal:
        recorded = "approval.refused" if isinstance(refusal, ApprovalRefused) else "transition.refused"
        _refused(console, refusal.code, refusal.message, recorded=recorded)
        return REFUSED
    except AccessRefusedError as exc:
        console.error(f"REFUSED ({exc.code}): {exc.message}")
        if exc.hint:
            console.wrap(f"Hint: {exc.hint}", indent=2, hang=6, to_err=True)
        return REFUSED
    except IntegrityViolation as exc:
        console.error(f"INTEGRITY FAILURE: {exc.workflow_id} failed verification; nothing was changed.")
        for problem in exc.problems[:20]:
            console.wrap(f"- {problem}", indent=2, hang=2, to_err=True)
        return REFUSED
    except NotFoundError as exc:
        _problem(console, "NOT FOUND", exc)
        return REFUSED
    except (InputError, RunnerBusyError, ModelUnavailableError) as exc:
        label = ("RUNNER BUSY" if isinstance(exc, RunnerBusyError)
                 else "MODEL NOT READY" if isinstance(exc, ModelUnavailableError) else "INPUT PROBLEM")
        _problem(console, label, exc)
        return PROBLEM
    except (StaffDirectoryError, KnowledgeDataError) as exc:
        console.error(f"DATA PROBLEM: {type(exc).__name__} (check data/staff.json and data/knowledge/)")
        return PROBLEM
    except ControlledError as exc:
        _problem(console, "ERROR", exc)
        return REFUSED
    except KeyboardInterrupt:
        console.error("Interrupted. Any step that was in progress was not committed; its attempt is recorded as "
                      "abandoned and the next 'opslab run' starts it again.")
        return INTERRUPTED
    except Exception as exc:  # noqa: BLE001 - last resort: never print arbitrary exception text
        logger.error("unexpected %s in '%s'", type(exc).__name__, args.command)
        console.error(f"UNEXPECTED ERROR ({type(exc).__name__}). Details are withheld because they could contain model "
                      "or document text. Run 'opslab verify' to check that the records are intact.")
        return REFUSED
    finally:
        ctx.close()

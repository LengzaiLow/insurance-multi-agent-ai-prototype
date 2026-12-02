"""Drive ``opslab`` in-process, as a user would, against one SQLite file.

Each call is one CLI invocation, so it opens a fresh store, engine and services, exactly like
separate commands typed in a terminal (and like restarting the application between commands).
Agents are scripted by default; the live tests pass ``real_model=True``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fakes import ScriptedBusinessAgent, ScriptedRiskAgent, TickingClock

from ops_lab.agents.ports import AgentPorts
from ops_lab.cli import CliEnvironment, main
from ops_lab.config import PROJECT_ROOT
from ops_lab.llm import OllamaStatus
from ops_lab.store import SqliteStore

PRP1 = str(PROJECT_ROOT / "data" / "proposals" / "PRP-0001.json")
PRP2 = str(PROJECT_ROOT / "data" / "proposals" / "PRP-0002.json")
READY = OllamaStatus("http://localhost:11434", "scripted", reachable=True, model_available=True, server_version="test")
DOWN = OllamaStatus("http://localhost:11434", "scripted", reachable=False,
                    problem="the local Ollama server is not reachable")


@dataclass
class Result:
    code: int
    out: str
    err: str

    @property
    def text(self) -> str:
        return self.out + self.err

    @property
    def flat(self) -> str:
        """stdout and stderr with all whitespace runs collapsed, so wrapped lines still match."""
        return " ".join(self.text.split())


@dataclass
class CliHarness:
    db: Path
    capsys: Any
    business: ScriptedBusinessAgent = field(default_factory=ScriptedBusinessAgent)
    risk: ScriptedRiskAgent = field(default_factory=ScriptedRiskAgent)
    model_ready: bool = True
    real_model: bool = False
    interactive: bool = False
    answers: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)
    clock: TickingClock = field(default_factory=TickingClock)
    ports: AgentPorts | None = None  # e.g. the real M3 agents on a scripted model; default: scripted agents

    def _input(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else ""

    def env(self) -> CliEnvironment:
        if self.real_model:
            return CliEnvironment(is_interactive=lambda: False, sleep=lambda _: None)
        return CliEnvironment(
            ports_factory=lambda _: self.ports or AgentPorts(business=self.business, risk=self.risk),
            llm_check=lambda _: READY if self.model_ready else DOWN,
            clock=self.clock, input_fn=self._input, is_interactive=lambda: self.interactive, sleep=lambda _: None,
        )

    def __call__(self, *argv: str) -> Result:
        self.capsys.readouterr()  # discard anything printed before this command
        code = main([*argv, "--db", str(self.db)], self.env())
        captured = self.capsys.readouterr()
        return Result(code, captured.out, captured.err)

    # ------------------------------------------------------------------ inspection (read-only)

    def store(self) -> SqliteStore:
        return SqliteStore(self.db)

    def inspect(self, fn):
        store = self.store()
        try:
            return fn(store)
        finally:
            store.close()

    def state(self, wid: str = "WF-0001") -> str:
        return self.inspect(lambda s: s.require_workflow(wid).state)

    def events(self, wid: str | None = None):
        return self.inspect(lambda s: s.list_events(wid))

    def event_types(self, wid: str | None = None) -> list[str]:
        return [e.event_type for e in self.events(wid)]

    def package_sha(self, wid: str = "WF-0001") -> str:
        from ops_lab.staff import StaffDirectory
        from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, ApprovalService

        def read(store: SqliteStore) -> str:
            staff = StaffDirectory.from_json_file(PROJECT_ROOT / "data" / "staff.json")
            checkpoint = ApprovalService(store, PROCESS_CHANGE_DEFINITION, staff).open_checkpoint(wid)
            assert checkpoint is not None, f"{wid} has no open checkpoint"
            return checkpoint.package_sha256

        return self.inspect(read)


def reset_cli_logging() -> None:
    """Undo the CLI's logging configuration so other tests see the default setup."""
    package = logging.getLogger("ops_lab")
    for handler in [h for h in package.handlers if getattr(h, "_opslab", False)]:
        package.removeHandler(handler)
    package.setLevel(logging.NOTSET)
    logging.getLogger("ops_lab.workflows.engine").setLevel(logging.NOTSET)

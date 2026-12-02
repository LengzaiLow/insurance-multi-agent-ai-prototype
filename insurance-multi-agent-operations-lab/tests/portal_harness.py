"""Drive the Streamlit portals headlessly with ``streamlit.testing.v1.AppTest``.

* The portals read ``OPSLAB_DB_PATH``, so each test gets its own database file.
* The model check is replaced (``ui.model_status``), so no test needs Ollama.
* The background launcher is replaced (``ui.launch_runner``) by an in-process run of the same
  ``runner.run_once`` with scripted agents. It takes the same runner lock, so the portal's
  lock and duplicate-launch logic is exercised for real. Only the process boundary is skipped;
  ``tests/unit/app`` and ``tests/integration/test_portals_runner.py`` cover the real background
  process.
* Each ``AppTest`` is one browser session. A new instance is a new session, which is how the
  tests check persistence after the portals restart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from fakes import ScriptedBusinessAgent, ScriptedRiskAgent, TickingClock
from streamlit.testing.v1 import AppTest

from ops_lab.agents.ports import AgentPorts
from ops_lab.app import LabApp, acting_as, actions, runner
from ops_lab.config import PROJECT_ROOT
from ops_lab.llm import OllamaStatus
from ops_lab.portals import ui

BUSINESS = str(PROJECT_ROOT / "src" / "ops_lab" / "portals" / "business_app.py")
RISK = str(PROJECT_ROOT / "src" / "ops_lab" / "portals" / "risk_app.py")
PRP1 = PROJECT_ROOT / "data" / "proposals" / "PRP-0001.json"
PRP2 = PROJECT_ROOT / "data" / "proposals" / "PRP-0002.json"
READY = OllamaStatus("http://localhost:11434", "qwen3:8b", reachable=True, model_available=True, server_version="t")
DOWN = OllamaStatus("http://localhost:11434", "qwen3:8b", reachable=False,
                    problem="the local Ollama server is not reachable")


@dataclass
class PortalLab:
    db: Path
    monkeypatch: object
    business: ScriptedBusinessAgent = field(default_factory=ScriptedBusinessAgent)
    risk: ScriptedRiskAgent = field(default_factory=ScriptedRiskAgent)
    model_ready: bool = True
    launches: list[tuple[str, ...]] = field(default_factory=list)
    clock: TickingClock = field(default_factory=TickingClock)

    def __post_init__(self) -> None:
        mp = self.monkeypatch
        mp.setenv("OPSLAB_DB_PATH", str(self.db))
        mp.setenv("OPSLAB_OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listens: never a real model
        mp.setattr(ui, "model_status", lambda app: READY if self.model_ready else DOWN)
        mp.setattr(ui, "launch_runner", self._launch)
        with self.app():  # create the database, as a first submission would
            pass

    # ------------------------------------------------------------------ the lab behind the portals

    def app(self) -> LabApp:
        return LabApp.open(db_path=self.db, clock=self.clock,
                           ports_factory=lambda _: AgentPorts(business=self.business, risk=self.risk),
                           llm_check=lambda _: READY if self.model_ready else DOWN)

    def _launch(self, portal_app: LabApp, workflow_ids) -> runner.BackgroundRun:
        ids = tuple(workflow_ids)
        self.launches.append(ids)
        with self.app() as app:
            runner.run_once(app, workflow_ids=ids or None)
        return runner.BackgroundRun(0, self.db.parent / "in-process.log", ())

    def submit(self, proposal: Path = PRP2, by: str = "STF-006") -> str:
        with self.app() as app:
            return actions.submit(app, proposal, acting_as(app.staff, by)).workflow.workflow_id

    def run(self) -> None:
        with self.app() as app:
            runner.run_once(app)

    def at_risk_review(self, proposal: Path = PRP2, by: str = "STF-006") -> str:
        wid = self.submit(proposal, by)
        self.run()
        assert self.state(wid) == "awaiting_risk_review"
        return wid

    def decide(self, wid: str, checkpoint: str, by: str, decision: str, *, conditions=()) -> None:
        with self.app() as app:
            sha = app.approvals.open_checkpoint(wid).package_sha256
            request = actions.prepare_decision(app, wid, actor=acting_as(app.staff, by), checkpoint=checkpoint,
                                               decision=decision, rationale="Recorded by the test harness.",
                                               package=sha, conditions=conditions)
            actions.decide(app, request)

    def state(self, wid: str = "WF-0001") -> str:
        with self.app() as app:
            return app.store.require_workflow(wid).state

    def package_sha(self, wid: str = "WF-0001") -> str:
        with self.app() as app:
            return app.approvals.open_checkpoint(wid).package_sha256

    def events(self, wid: str | None = None):
        with self.app() as app:
            return app.store.list_events(wid)

    def count(self, kind: str, wid: str = "WF-0001") -> int:
        return sum(1 for e in self.events(wid) if e.event_type == kind)

    def workflows(self) -> list[str]:
        with self.app() as app:
            return [w.workflow_id for w in app.store.list_workflows()]

    # ------------------------------------------------------------------ portal sessions

    def portal(self, script: str, *, page: str | None = None, acting: str | None = None,
               workflow: str | None = None, workflow_key: str = "workflow") -> AppTest:
        at = AppTest.from_file(script, default_timeout=60)
        at.run()
        check(at)
        if acting:
            at.sidebar.selectbox(key="acting_as").set_value(acting).run()
        if page:
            at.sidebar.radio(key="page").set_value(page).run()
        if workflow:
            at.selectbox(key=workflow_key).set_value(workflow).run()
        check(at)
        return at


def check(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def text(at: AppTest) -> str:
    """Every visible text element of the page, joined (Markdown as written by the portal)."""
    parts = []
    for kind in ("title", "header", "subheader", "markdown", "caption", "info", "warning", "error", "success",
                 "code", "metric"):
        for element in getattr(at, kind):
            parts.append(str(getattr(element, "value", "")))
            parts.append(str(getattr(element, "label", "")))
    parts += [str(b.label) for b in at.button]
    return "\n".join(parts)


def button(at: AppTest, label: str):
    matches = [b for b in at.button if b.label == label]
    assert matches, f"no button {label!r}; buttons: {[b.label for b in at.button]}"
    return matches[0]


def plain(markdown: str) -> str:
    """Markdown with backslash escapes removed, for readable assertions."""
    return markdown.replace("\\", "")

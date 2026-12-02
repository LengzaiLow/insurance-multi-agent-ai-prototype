"""The composition root: one object that opens everything a front end needs.

Front ends (the M4 command line, the M5 Streamlit portals) open a ``LabApp`` and then use
the application layer in ``ops_lab.app``:

* ``queries``: read models (lists, details, findings, evidence, messages, audit, review
  packages). These are read-only.
* ``actions``: human actions, which call ``WorkflowService`` and ``ApprovalService``.
* ``runner``: agent work, through the workflow engine, under the single-runner lock.

No front end opens SQLite itself, builds a state transition, or writes an approval. Every
change goes through the M1 services or the engine, which enforce the rules and write the
audit trail.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ops_lab.agents.ports import AgentPorts
from ops_lab.config import Settings
from ops_lab.knowledge import KnowledgeBase
from ops_lab.llm import OllamaStatus, check_ollama
from ops_lab.staff import StaffDirectory
from ops_lab.store import SqliteStore
from ops_lab.workflows import (
    PROCESS_CHANGE_DEFINITION,
    ApprovalService,
    SqliteWorkflowEngine,
    WorkflowService,
    build_steps,
)
from ops_lab.workflows.engine import StepObserver
from ops_lab.workflows.model import WorkflowDefinition

PortsFactory = Callable[[Settings], AgentPorts]
ModelCheck = Callable[[Settings], OllamaStatus]


def ollama_ports(settings: Settings) -> AgentPorts:
    # Imported here so that read-only commands never load the agent stack.
    from ops_lab.agents.runtime import build_ollama_ports

    return build_ollama_ports(settings)


@dataclass
class LabApp:
    settings: Settings
    store: SqliteStore
    staff: StaffDirectory
    definition: WorkflowDefinition
    workflows: WorkflowService
    approvals: ApprovalService
    ports_factory: PortsFactory = ollama_ports
    llm_check: ModelCheck = check_ollama
    _knowledge: KnowledgeBase | None = field(default=None, repr=False)

    @classmethod
    def open(
        cls,
        settings: Settings | None = None,
        *,
        db_path: Path | str | None = None,
        clock: Callable[[], datetime] | None = None,
        ports_factory: PortsFactory | None = None,
        llm_check: ModelCheck | None = None,
        knowledge: KnowledgeBase | None = None,
        read_only: bool = False,
    ) -> LabApp:
        settings = settings or Settings.from_env()
        if db_path is not None:
            settings = settings.model_copy(update={"db_path": Path(db_path).resolve()})
        store = SqliteStore(settings.db_path, read_only=read_only, **({"clock": clock} if clock else {}))
        staff = StaffDirectory.from_json_file(settings.staff_path)
        definition = PROCESS_CHANGE_DEFINITION
        return cls(
            settings=settings, store=store, staff=staff, definition=definition,
            workflows=WorkflowService(store, definition, staff), approvals=ApprovalService(store, definition, staff),
            ports_factory=ports_factory or ollama_ports, llm_check=llm_check or check_ollama, _knowledge=knowledge,
        )

    @property
    def knowledge(self) -> KnowledgeBase:
        if self._knowledge is None:
            self._knowledge = KnowledgeBase.from_directory(self.settings.knowledge_dir)
        return self._knowledge

    def engine(self, observer: StepObserver | None = None) -> SqliteWorkflowEngine:
        """The workflow engine bound to the configured agents (the local Ollama agents by default)."""
        return SqliteWorkflowEngine(
            self.store, self.definition, build_steps(self.ports_factory(self.settings), self.knowledge), self.staff,
            max_attempts=self.settings.max_step_attempts, observer=observer,
        )

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> LabApp:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

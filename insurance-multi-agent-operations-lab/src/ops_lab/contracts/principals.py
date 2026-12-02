"""Who acts, sends and receives.

Four kinds of principal:

* ``HumanPrincipal``: a member of staff in the (fictional) staff directory. Only humans
  can make approval decisions.
* ``AgentPrincipal``: one of the three department agents. Agents author content. They
  never change workflow state and never decide anything.
* ``SystemPrincipal``: deterministic lab components (orchestrator, approval service,
  workflow service).
* ``RoleQueue``: a recipient only. An approval request goes to "whoever holds the Risk
  Reviewer role", not to a named person.

The ``kind`` field is a discriminator, so a stored principal always parses back into
exactly the right class. That makes ``isinstance(actor, HumanPrincipal)`` checks reliable.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from ops_lab.contracts.base import Contract, Role, StaffId

AgentId = Literal["business-operations", "risk-compliance", "claims-review"]
AGENT_IDS: tuple[str, ...] = ("business-operations", "risk-compliance", "claims-review")
SystemComponent = Literal["orchestrator", "approval-service", "workflow-service"]


class HumanPrincipal(Contract):
    kind: Literal["human"] = "human"
    staff_id: StaffId


class AgentPrincipal(Contract):
    kind: Literal["agent"] = "agent"
    agent_id: AgentId


class SystemPrincipal(Contract):
    kind: Literal["system"] = "system"
    component: SystemComponent


class RoleQueue(Contract):
    kind: Literal["role"] = "role"
    role: Role


Actor = Annotated[HumanPrincipal | AgentPrincipal | SystemPrincipal, Field(discriminator="kind")]
Recipient = Annotated[
    HumanPrincipal | AgentPrincipal | SystemPrincipal | RoleQueue, Field(discriminator="kind")
]

BUSINESS_AGENT = AgentPrincipal(agent_id="business-operations")
RISK_AGENT = AgentPrincipal(agent_id="risk-compliance")
CLAIMS_AGENT = AgentPrincipal(agent_id="claims-review")
ORCHESTRATOR = SystemPrincipal(component="orchestrator")
APPROVAL_SERVICE = SystemPrincipal(component="approval-service")
WORKFLOW_SERVICE = SystemPrincipal(component="workflow-service")


def principal_key(principal: HumanPrincipal | AgentPrincipal | SystemPrincipal | RoleQueue) -> str:
    """Stable string form used in the database and routing rules, e.g. ``agent:risk-compliance``."""
    if isinstance(principal, HumanPrincipal):
        return f"human:{principal.staff_id}"
    if isinstance(principal, AgentPrincipal):
        return f"agent:{principal.agent_id}"
    if isinstance(principal, SystemPrincipal):
        return f"system:{principal.component}"
    if isinstance(principal, RoleQueue):
        return f"role:{principal.role}"
    raise TypeError(f"not a principal: {principal!r}")


def human(staff_id: str) -> HumanPrincipal:
    return HumanPrincipal(staff_id=staff_id)

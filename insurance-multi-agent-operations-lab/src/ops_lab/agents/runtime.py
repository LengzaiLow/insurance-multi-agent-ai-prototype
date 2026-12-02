"""Composition: build the Ollama-backed agent ports from settings.

One ``OllamaChatClient`` serves both agents. The engine runs steps one at a time, so the local
model handles one request at a time. There is no parallel inference.
"""

from __future__ import annotations

from ops_lab.agents.base import AgentLimits
from ops_lab.agents.business import OllamaBusinessAgent
from ops_lab.agents.ports import AgentPorts
from ops_lab.agents.risk import OllamaRiskAgent
from ops_lab.config import Settings
from ops_lab.llm.client import ChatClient, OllamaChatClient


def build_ollama_ports(settings: Settings, *, client: ChatClient | None = None) -> AgentPorts:
    shared = client or OllamaChatClient(settings)
    limits = AgentLimits.from_settings(settings)
    return AgentPorts(business=OllamaBusinessAgent(shared, limits), risk=OllamaRiskAgent(shared, limits))

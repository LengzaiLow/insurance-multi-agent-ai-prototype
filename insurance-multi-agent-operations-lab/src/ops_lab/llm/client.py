"""Local Ollama chat client behind a small, testable interface (the v1 pattern).

The agents depend on the ``ChatClient`` protocol, not on the Ollama SDK. Tests use a
scripted fake. The live tests and the demo use ``OllamaChatClient`` against the local
server.

Rules carried over from v1:

* only a local Ollama server is contacted, and models are never pulled automatically;
* SDK errors become a few application errors with **fixed messages**. These are
  ``ControlledError``s, safe for the audit log. The SDK's own error text is never passed on;
* the request is logged at DEBUG as metadata only (timings and counts), never content.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import ollama

from ops_lab.config import Settings
from ops_lab.errors import ControlledError

logger = logging.getLogger(__name__)


class LLMError(ControlledError):
    """Base class for problems talking to the local model. ``code`` is stable."""

    code = "llm_error"


class LLMUnavailableError(LLMError):
    code = "llm_unavailable"


class LLMModelNotFoundError(LLMError):
    code = "llm_model_missing"


class LLMTimeoutError(LLMError):
    code = "llm_timeout"


class LLMResponseError(LLMError):
    code = "llm_response_error"


@dataclass(frozen=True)
class ToolCallRequest:
    """A tool call proposed by the model. Its arguments are untrusted until validated."""

    name: str
    arguments: Any


@dataclass(frozen=True)
class ChatResult:
    """One model response, normalised away from SDK types."""

    content: str
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: float = 0.0  # wall clock, measured by us
    server_ms: float | None = None  # Ollama's own total_duration, when reported
    done_reason: str | None = None


class ChatClient(Protocol):
    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult: ...


class OllamaChatClient:
    """``ChatClient`` using the official Ollama Python SDK, against a local server."""

    def __init__(self, settings: Settings, sdk_client: Any | None = None) -> None:
        self.model = settings.ollama_model
        self.host = settings.ollama_host
        self.timeout = settings.ollama_timeout_seconds
        self.think = settings.ollama_think
        self.options = {
            "temperature": settings.ollama_temperature,
            "seed": settings.ollama_seed,
            "num_ctx": settings.ollama_num_ctx,
        }
        self._client = sdk_client or ollama.Client(host=self.host, timeout=self.timeout)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        started = time.perf_counter()
        try:
            response = self._client.chat(
                model=self.model, messages=messages, tools=tools or None, format=response_format,
                options=self.options, think=self.think, stream=False,
            )
        except ConnectionError as exc:  # the SDK converts httpx.ConnectError into this
            raise LLMUnavailableError("the local Ollama server is not reachable") from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"the local model did not respond within {self.timeout:.0f} seconds") from exc
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise LLMModelNotFoundError(f"model {self.model} is not available in the local Ollama server") from exc
            raise LLMResponseError(f"the local Ollama server returned HTTP {exc.status_code}") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError("communication with the local Ollama server failed") from exc
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        message = response.message
        calls = [ToolCallRequest(call.function.name, call.function.arguments) for call in (message.tool_calls or [])]
        total = getattr(response, "total_duration", None)
        logger.debug("LLM call: %.0f ms, %d tool call(s)", duration_ms, len(calls))
        return ChatResult(
            content=message.content or "", tool_calls=calls, prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count, duration_ms=duration_ms,
            server_ms=round(total / 1_000_000, 1) if isinstance(total, int) else None,
            done_reason=getattr(response, "done_reason", None),
        )


@dataclass(frozen=True)
class OllamaStatus:
    host: str
    model: str
    reachable: bool
    model_available: bool = False
    supports_tools: bool | None = None
    server_version: str | None = None
    problem: str | None = None

    @property
    def ready(self) -> bool:
        return self.reachable and self.model_available and self.supports_tools is not False


def check_ollama(settings: Settings, *, sdk_client: Any | None = None, http_client: Any | None = None) -> OllamaStatus:
    """Is the local server up, and is the configured model pulled? Never downloads anything."""
    host, model = settings.ollama_host, settings.ollama_model
    http = http_client or httpx
    try:
        response = http.get(f"{host}/api/version", timeout=5.0)
        response.raise_for_status()
        version = response.json().get("version")
    except (httpx.HTTPError, ValueError):
        return OllamaStatus(host, model, reachable=False, problem="the local Ollama server is not reachable")
    client = sdk_client or ollama.Client(host=host, timeout=10.0)
    try:
        installed = {entry.model for entry in client.list().models}
        if model not in installed and f"{model}:latest" not in installed:
            return OllamaStatus(host, model, reachable=True, server_version=version,
                                problem=f"model {model} is not pulled (run: ollama pull {model})")
        capabilities = getattr(client.show(model), "capabilities", None)
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError):
        return OllamaStatus(host, model, reachable=True, server_version=version,
                            problem="the local Ollama server could not describe the model")
    return OllamaStatus(host, model, reachable=True, model_available=True, server_version=version,
                        supports_tools=None if capabilities is None else "tools" in capabilities)

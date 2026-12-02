"""Ollama chat client behind a small, testable interface.

The rest of the application depends on the ``ChatClient`` protocol, not on the Ollama SDK.
That means tests can use a scripted fake client (fast, deterministic, no GPU), and SDK
errors are translated into a handful of application errors the CLI and UI can explain.

Only a local Ollama server is ever contacted. Models are never pulled automatically: if the
configured model is missing, the error tells the user which command to run.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import ollama

from claims_assistant.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base class for problems talking to the local model."""


class LLMUnavailableError(LLMError):
    """Ollama is not running or cannot be reached."""


class LLMModelNotFoundError(LLMError):
    """The configured model has not been pulled into Ollama."""


class LLMTimeoutError(LLMError):
    """The model did not answer within the configured timeout."""


class LLMResponseError(LLMError):
    """Ollama returned an error for the request."""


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
    thinking: str | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: float = 0.0


class ChatClient(Protocol):
    """What the agent needs from a chat model."""

    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult: ...


class OllamaChatClient:
    """``ChatClient`` implementation using the official Ollama Python SDK."""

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
                model=self.model,
                messages=messages,
                tools=tools or None,
                format=response_format,
                options=self.options,
                think=self.think,
                stream=False,
            )
        except ConnectionError as exc:  # the SDK converts httpx.ConnectError into this
            raise LLMUnavailableError(
                f"Ollama is not reachable at {self.host}. Start Ollama and try again."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"{self.model} did not respond within {self.timeout:.0f} seconds."
            ) from exc
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise LLMModelNotFoundError(
                    f"Model '{self.model}' is not available in Ollama. Pull it first with: ollama pull {self.model}"
                ) from exc
            raise LLMResponseError(f"Ollama returned an error: {exc.error}") from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Could not communicate with Ollama at {self.host}: {exc}") from exc

        duration_ms = (time.perf_counter() - started) * 1000
        message = response.message
        calls = [
            ToolCallRequest(name=call.function.name, arguments=call.function.arguments)
            for call in (message.tool_calls or [])
        ]
        logger.debug("LLM call took %.0f ms, %d tool call(s)", duration_ms, len(calls))
        return ChatResult(
            content=message.content or "",
            tool_calls=calls,
            thinking=message.thinking,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            duration_ms=round(duration_ms, 1),
        )


@dataclass(frozen=True)
class OllamaStatus:
    """Readiness of the local model, shown in the CLI and the UI sidebar."""

    host: str
    model: str
    reachable: bool
    model_available: bool = False
    server_version: str | None = None
    model_digest: str | None = None
    parameter_size: str | None = None
    quantization: str | None = None
    supports_tools: bool | None = None
    error: str | None = None

    @property
    def ready(self) -> bool:
        return self.reachable and self.model_available and self.supports_tools is not False


def check_ollama(settings: Settings, *, sdk_client: Any | None = None, http_client: Any | None = None) -> OllamaStatus:
    """Check that Ollama is running and that the configured model is pulled. Never downloads."""
    host, model = settings.ollama_host, settings.ollama_model
    http = http_client or httpx
    try:
        version_response = http.get(f"{host}/api/version", timeout=5.0)
        version_response.raise_for_status()
        server_version = version_response.json().get("version")
    except (httpx.HTTPError, ValueError) as exc:
        return OllamaStatus(host, model, reachable=False, error=f"Ollama is not reachable at {host} ({exc}).")

    client = sdk_client or ollama.Client(host=host, timeout=10.0)
    try:
        installed = {entry.model: entry for entry in client.list().models}
        entry = installed.get(model) or installed.get(f"{model}:latest")
        if entry is None:
            return OllamaStatus(
                host, model, reachable=True, server_version=server_version,
                error=f"Model '{model}' is not pulled. Run: ollama pull {model}",
            )
        details = getattr(entry, "details", None)
        capabilities = getattr(client.show(model), "capabilities", None)
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError) as exc:
        return OllamaStatus(host, model, reachable=True, server_version=server_version, error=str(exc))

    return OllamaStatus(
        host, model, reachable=True, model_available=True, server_version=server_version,
        model_digest=getattr(entry, "digest", None),
        parameter_size=getattr(details, "parameter_size", None),
        quantization=getattr(details, "quantization_level", None),
        supports_tools=None if capabilities is None else "tools" in capabilities,
    )

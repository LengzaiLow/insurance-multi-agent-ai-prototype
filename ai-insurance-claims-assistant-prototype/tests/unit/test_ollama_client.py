"""The Ollama SDK wrapper: request options, response conversion and error translation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import ollama
import pytest

from claims_assistant.config import Settings
from claims_assistant.llm.client import (
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaChatClient,
    check_ollama,
)


class FakeSdk:
    """Stands in for ollama.Client: returns a prepared response or raises an error."""

    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_request_uses_configured_model_options_and_converts_tool_calls() -> None:
    response = ollama.ChatResponse(
        model="qwen3:8b",
        message=ollama.Message(role="assistant", content="", tool_calls=[
            ollama.Message.ToolCall(function=ollama.Message.ToolCall.Function(name="get_claim", arguments={"claim_id": "CLM-1004"})),
        ]),
        prompt_eval_count=120,
        eval_count=15,
    )
    sdk = FakeSdk(response)
    settings = Settings(ollama_temperature=0.0, ollama_seed=7, ollama_num_ctx=8192, ollama_think=False)

    result = OllamaChatClient(settings, sdk_client=sdk).chat([{"role": "user", "content": "hi"}], tools=[{"x": 1}])

    [call] = sdk.calls
    assert call["model"] == "qwen3:8b"
    assert call["options"] == {"temperature": 0.0, "seed": 7, "num_ctx": 8192}
    assert call["think"] is False and call["stream"] is False
    assert [(c.name, c.arguments) for c in result.tool_calls] == [("get_claim", {"claim_id": "CLM-1004"})]
    assert (result.prompt_tokens, result.output_tokens) == (120, 15)


@pytest.mark.parametrize(
    ("error", "expected", "message"),
    [
        (ConnectionError("refused"), LLMUnavailableError, "not reachable"),
        (httpx.ReadTimeout("slow"), LLMTimeoutError, "did not respond"),
        (ollama.ResponseError("model 'qwen3:8b' not found", 404), LLMModelNotFoundError, "ollama pull qwen3:8b"),
        (ollama.ResponseError("out of memory", 500), LLMResponseError, "out of memory"),
    ],
)
def test_sdk_errors_become_application_errors(error: Exception, expected: type[Exception], message: str) -> None:
    client = OllamaChatClient(Settings(), sdk_client=FakeSdk(error))

    with pytest.raises(expected, match=message):
        client.chat([{"role": "user", "content": "hi"}])


class FakeHttp:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def get(self, url: str, timeout: float) -> Any:
        if self.error:
            raise self.error
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"version": "0.40.16"})


class FakeModelSdk:
    def __init__(self, models: list[str], capabilities: list[str] | None = None) -> None:
        self.models = models
        self.capabilities = capabilities

    def list(self) -> Any:
        details = SimpleNamespace(parameter_size="8.2B", quantization_level="Q4_K_M")
        return SimpleNamespace(models=[SimpleNamespace(model=m, digest="abc123", details=details) for m in self.models])

    def show(self, model: str) -> Any:
        return SimpleNamespace(capabilities=self.capabilities)


def test_status_when_ollama_is_not_running() -> None:
    status = check_ollama(Settings(), http_client=FakeHttp(httpx.ConnectError("refused")))

    assert not status.reachable and not status.ready


def test_status_when_the_model_is_not_pulled() -> None:
    status = check_ollama(Settings(), http_client=FakeHttp(), sdk_client=FakeModelSdk(models=["llama3:8b"]))

    assert status.reachable and not status.model_available
    assert "ollama pull qwen3:8b" in status.error


def test_status_when_ready() -> None:
    status = check_ollama(Settings(), http_client=FakeHttp(),
                          sdk_client=FakeModelSdk(models=["qwen3:8b"], capabilities=["completion", "tools"]))

    assert status.ready
    assert (status.server_version, status.quantization, status.supports_tools) == ("0.40.16", "Q4_K_M", True)


def test_status_reports_a_model_without_tool_support_as_not_ready() -> None:
    status = check_ollama(Settings(), http_client=FakeHttp(),
                          sdk_client=FakeModelSdk(models=["qwen3:8b"], capabilities=["completion"]))

    assert not status.ready

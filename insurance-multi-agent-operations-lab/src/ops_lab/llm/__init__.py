"""Local LLM access: the Ollama client, allow-listed tools and the bounded agent loop."""

from ops_lab.llm.client import (
    ChatClient,
    ChatResult,
    LLMError,
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaChatClient,
    OllamaStatus,
    ToolCallRequest,
    check_ollama,
)
from ops_lab.llm.loop import Conversation, DraftResult, LLMCall
from ops_lab.llm.tools import UNTRUSTED_NOTICE, Toolbox, ToolDefinition, ToolExecution, ToolFailure

__all__ = [
    "UNTRUSTED_NOTICE",
    "ChatClient",
    "ChatResult",
    "Conversation",
    "DraftResult",
    "LLMCall",
    "LLMError",
    "LLMModelNotFoundError",
    "LLMResponseError",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "OllamaChatClient",
    "OllamaStatus",
    "ToolCallRequest",
    "ToolDefinition",
    "ToolExecution",
    "ToolFailure",
    "Toolbox",
    "check_ollama",
]

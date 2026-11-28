"""LLM gateway. Independent of the agent loop, MCP, sessions and interfaces."""

from .base import Provider
from .gateway import Gateway, build_provider
from .types import (
    Completion,
    Message,
    ModelInfo,
    ProviderError,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolSpec,
    Usage,
)

__all__ = [
    "Completion",
    "Gateway",
    "Message",
    "ModelInfo",
    "Provider",
    "ProviderError",
    "ReasoningDelta",
    "StreamEvent",
    "TextDelta",
    "ToolCall",
    "ToolCallDelta",
    "ToolSpec",
    "Usage",
    "build_provider",
]

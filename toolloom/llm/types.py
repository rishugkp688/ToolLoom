"""Provider-neutral message and streaming types.

Everything above the gateway (agent loop, sessions, interfaces) speaks these
types only. Wire formats (OpenAI, Anthropic, ...) are translated inside the
individual provider adapters.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def context_tokens(self) -> int:
        """Tokens the prompt occupied (what counts against the context window)."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


# Image types every vision-capable provider accepts, by file extension.
IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
# Anthropic's per-image limit is 5 MB of base64, which is about 3.75 MB of raw bytes.
MAX_IMAGE_BYTES = 3_750_000
IMAGE_TOKENS = 1_600  # rough cost of one image in the context window


@dataclass
class Image:
    """An image for the model: base64 data plus its media type."""

    media_type: str
    data: str

    @classmethod
    def from_bytes(cls, raw: bytes, media_type: str | None = None) -> Image:
        media_type = media_type or sniff_image(raw)
        if media_type not in IMAGE_TYPES.values():
            raise ValueError("not a PNG, JPEG, GIF or WebP image")
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError(
                f"image is {len(raw) / 1e6:.1f} MB; the limit is {MAX_IMAGE_BYTES / 1e6:.2f} MB. "
                "Downscale it first (for example with Pillow's Image.thumbnail)."
            )
        return cls(media_type, base64.b64encode(raw).decode("ascii"))

    @classmethod
    def from_file(cls, path: str | Path) -> Image:
        path = Path(path)
        media_type = IMAGE_TYPES.get(path.suffix.lower())
        if media_type is None:
            raise ValueError(f"{path.name} is not a PNG, JPEG, GIF or WebP image")
        return cls.from_bytes(path.read_bytes(), media_type)

    @property
    def size(self) -> int:
        """Size of the decoded image in bytes."""
        return len(self.data) * 3 // 4 - self.data[-2:].count("=")


def sniff_image(raw: bytes) -> str | None:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


@dataclass
class Message:
    role: Role
    content: str = ""
    # user and tool messages: images shown to the model
    images: list[Image] = field(default_factory=list)
    # assistant only
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None
    reasoning_signature: str | None = None  # Anthropic thinking signature
    # tool only
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False
    # bookkeeping (never sent to a model)
    usage: Usage | None = None
    stop_reason: str | None = None
    model: str | None = None
    duration_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return {k: v for k, v in data.items() if v not in (None, [], "", False)} | {
            "role": self.role
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        data = dict(data)
        data["tool_calls"] = [ToolCall(**c) for c in data.get("tool_calls") or []]
        data["images"] = [Image(**i) for i in data.get("images") or []]
        if data.get("usage"):
            data["usage"] = Usage(**data["usage"])
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ModelInfo:
    id: str
    provider: str
    context_window: int | None = None
    label: str | None = None


# --- stream events -------------------------------------------------------------


@dataclass
class TextDelta:
    text: str
    type: str = "text_delta"


@dataclass
class ReasoningDelta:
    text: str
    type: str = "reasoning_delta"


@dataclass
class ToolCallDelta:
    """A tool call is being streamed (name known; arguments still arriving)."""

    index: int
    id: str
    name: str
    type: str = "tool_call_delta"


@dataclass
class Completion:
    """Final event of every stream: the assembled assistant message."""

    message: Message
    stop_reason: str  # end_turn | tool_use | max_tokens | refusal | ...
    usage: Usage
    type: str = "completion"


StreamEvent = TextDelta | ReasoningDelta | ToolCallDelta | Completion


class ProviderError(Exception):
    def __init__(self, message: str, *, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable

    @property
    def is_context_overflow(self) -> bool:
        text = str(self).lower()
        return self.status == 413 or any(
            marker in text
            for marker in (
                "context length",
                "context_length",
                "too long",
                "maximum context",
                "context window",
                "prompt is too long",
                "too many tokens",
            )
        )

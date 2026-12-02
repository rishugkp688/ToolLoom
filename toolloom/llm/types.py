"""Provider-neutral message and streaming types.

Everything above the gateway (agent loop, sessions, interfaces) speaks these
types only. Wire formats (OpenAI, Anthropic, ...) are translated inside the
individual provider adapters.
"""

from __future__ import annotations

import base64
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]

# Reasoning effort levels, lowest first. None means "the provider's default".
# Anthropic sends them as output_config.effort; OpenAI-compatible servers as
# reasoning_effort. Not every model accepts every level (or effort at all).
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def check_effort(effort: str | None) -> str | None:
    """Normalise an effort setting: a level from EFFORTS, or None for the default."""
    if effort is None or not str(effort).strip() or str(effort).strip().lower() == "default":
        return None
    value = str(effort).strip().lower()
    if value not in EFFORTS:
        raise ValueError(f"effort must be one of {', '.join(EFFORTS)} (or default)")
    return value


@dataclass(frozen=True)
class ModelCaps:
    """What a model accepts, as its provider adapter knows it. Add fields here (with a
    permissive default) when interfaces need to know more about a model."""

    efforts: tuple[str, ...] = EFFORTS  # supported effort levels, lowest first; () = none

    def clamp(self, effort: str | None) -> str | None:
        """The level actually sent for a requested one: itself when supported, else the
        nearest supported level below it (or the lowest), and None when the model
        takes no effort setting."""
        if effort is None or not self.efforts:
            return None
        if effort in self.efforts:
            return effort
        rank = EFFORTS.index(effort)
        below = [e for e in self.efforts if EFFORTS.index(e) <= rank]
        return below[-1] if below else self.efforts[0]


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
        """Typed by content, never by extension: a provider rejects an image whose bytes
        don't match its type, and the transcript would replay it on every later turn."""
        path = Path(path)
        if path.stat().st_size > MAX_IMAGE_BYTES * 4:  # don't load a huge file to refuse it
            raise ValueError(f"{path.name} is too large for an image")
        raw = path.read_bytes()
        if sniff_image(raw) is None:
            named = " is named like an image but" if path.suffix.lower() in IMAGE_TYPES else ""
            raise ValueError(f"{path.name}{named} is not a PNG, JPEG, GIF or WebP image")
        try:
            return cls.from_bytes(raw)
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from None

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
    reasoning_signature: str | None = None  # Anthropic thinking signature (legacy)
    # Opaque provider data an adapter replays verbatim, keyed by wire format
    # (e.g. {"anthropic": [content blocks]}: thinking blocks must go back unchanged).
    raw: dict[str, Any] | None = None
    # tool only
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False
    # bookkeeping (never sent to a model)
    usage: Usage | None = None
    stop_reason: str | None = None
    model: str | None = None
    provider: str | None = None  # the backend that produced it (set by the gateway)
    duration_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # `is False`, not `== False`: a 0 (say duration_ms=0) is a value worth keeping.
        empty = [k for k, v in data.items() if v is None or v is False or v in ([], "")]
        return {k: v for k, v in data.items() if k not in empty} | {"role": self.role}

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
    efforts: tuple[str, ...] | None = None  # filled in by the gateway from ModelCaps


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
    """A failed model call. ``code`` classifies it for callers that act on failures:
    auth, rate_limit, not_found, context_overflow, server, connection, bad_request,
    or provider (anything else). ``retryable``: the same request may succeed later."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        code: str | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self._code = code

    @property
    def code(self) -> str:
        if self.is_context_overflow:
            return "context_overflow"
        if self._code:
            return self._code
        status = self.status
        if status in (401, 403):
            return "auth"
        if status == 429:
            return "rate_limit"
        if status == 404 or (status == 400 and _unknown_model(str(self))):
            return "not_found"
        if status is not None and status >= 500:
            return "server"
        if status is not None and status >= 400:
            return "bad_request"
        return "provider"

    @property
    def is_context_overflow(self) -> bool:
        status = self.status
        if status in (401, 403, 429) or (status or 0) >= 500:
            return False  # e.g. a 429 "too many tokens per minute" is a rate limit
        text = str(self).lower()
        if status == 413 or any(marker in text for marker in _OVERFLOW_MARKERS):
            return True
        if _TOO_LONG.search(text):  # "prompt is too long", not "description: string too long"
            return True
        # "too many tokens" is an overflow unless it is a throttle ("please wait")
        return "too many tokens" in text and not any(t in text for t in _THROTTLE_MARKERS)


_OVERFLOW_MARKERS = (
    "context length",
    "context_length",  # OpenAI's context_length_exceeded
    "maximum context",
    "context window",
)
_TOO_LONG = re.compile(r"\b(prompt|input|messages?|request|conversation)( is| are)? too long\b")
_THROTTLE_MARKERS = ("wait", "try again", "per minute", "per second", "rate limit", "throttl")


def _unknown_model(text: str) -> bool:
    """A 400 that means "no such model" (some providers don't answer 404)."""
    text = text.lower()
    return "unsupported_model" in text or "model_not_found" in text or (
        "model" in text
        and any(m in text for m in ("not supported", "not found", "does not exist"))
    )

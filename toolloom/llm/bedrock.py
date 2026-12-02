"""Amazon Bedrock adapter (bedrock-runtime, through boto3).

One AWS account, two wire formats, like Command Code:

- Claude models get the Anthropic Messages body over ``InvokeModelWithResponseStream``,
  so thinking, effort, prompt caching and thinking-block replay work exactly as on
  Anthropic's own API (the stream carries the same events).
- Every other model (Nova, Llama, Mistral, DeepSeek, gpt-oss, Qwen...) goes through the
  ``ConverseStream`` API, Bedrock's one format for all of them.

Credentials, region, proxies and the CA bundle come from the usual AWS settings: the
default credential chain (env vars, ``~/.aws``, SSO, a profile), ``AWS_REGION`` or
``AWS_DEFAULT_REGION``, ``HTTPS_PROXY``/``NO_PROXY`` and ``AWS_CA_BUNDLE``. Config keys:
``region``, ``profile`` and ``endpoint_url``.

boto3 is synchronous: each request streams in a worker thread that hands events to the
event loop, and closing the stream (a stopped turn) ends the thread.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import os
import re
import threading
from collections.abc import AsyncIterator, Callable, Iterable
from contextlib import aclosing
from typing import Any

from .anthropic import (
    anthropic_payload,
    assemble_stream,
    claude_caps,
    claude_generation,
    claude_max_tokens,
)
from .base import guard_stream, parse_json_args
from .types import (
    EFFORTS,
    Completion,
    Image,
    Message,
    ModelCaps,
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

BEDROCK_ANTHROPIC_VERSION = "bedrock-2023-05-31"

# Bedrock error codes -> (HTTP status, retryable). Statuses feed ProviderError.code.
_ERRORS = {
    "ThrottlingException": (429, True),
    "ServiceQuotaExceededException": (429, True),
    "TooManyRequestsException": (429, True),
    "ServiceUnavailableException": (503, True),
    "ModelNotReadyException": (503, True),
    "InternalServerException": (500, True),
    "ModelStreamErrorException": (500, True),
    "ModelErrorException": (500, True),
    "ModelTimeoutException": (408, True),
    "AccessDeniedException": (403, False),
    "UnrecognizedClientException": (401, False),
    "InvalidSignatureException": (401, False),
    "ExpiredTokenException": (401, False),
    "ExpiredToken": (401, False),
    "ResourceNotFoundException": (404, False),
    "ValidationException": (400, False),
}
_STOP = {
    "model_context_window_exceeded": "context_overflow",
    "guardrail_intervened": "refusal",
    "content_filtered": "refusal",
}


def is_claude(model: str) -> bool:
    return "anthropic." in model.lower() or "claude" in model.lower()


def bedrock_context_window(model: str) -> int | None:
    """Bedrock's model list has no context sizes; these are the published ones."""
    m = model.lower()
    if is_claude(m):
        gen = claude_generation(m)
        return 1_000_000 if gen >= (4, 6) and "haiku-4" not in m else 200_000
    for marker, window in (
        ("nova-premier", 1_000_000), ("nova-micro", 128_000), ("nova", 300_000),
        ("llama4-scout", 3_500_000), ("llama4", 1_000_000), ("llama3", 128_000),
        ("gpt-oss", 128_000), ("deepseek", 128_000), ("mistral-large", 128_000),
    ):
        if marker in m:
            return window
    return None


CONVERSE_MAX_TOKENS = 8192


def converse_max_tokens(model: str) -> int:
    """maxTokens for a Converse request that names none (Bedrock's own defaults are a
    few hundred tokens). Meta's Llama models on Bedrock accept at most 2048."""
    return 2048 if "llama" in model.lower() else CONVERSE_MAX_TOKENS


def bedrock_caps(model: str) -> ModelCaps:
    if is_claude(model):
        return claude_caps(model)
    if "openai." in model.lower():  # gpt-oss & co take reasoning_effort
        return ModelCaps(efforts=("low", "medium", "high"))
    return ModelCaps(efforts=())


class BedrockProvider:
    claude_max_tokens = 32000

    def __init__(
        self,
        *,
        name: str,
        region: str | None = None,
        profile: str | None = None,
        endpoint_url: str | None = None,
        efforts: list[str] | None = None,
        max_retries: int = 3,
        runtime: Any = None,
        control: Any = None,
    ) -> None:
        self.name = name
        self.region = region
        self.profile = profile
        self.endpoint_url = endpoint_url
        self.max_retries = max_retries
        self.effort_override = (
            tuple(e for e in EFFORTS if e in {str(x).strip().lower() for x in efforts})
            if efforts is not None
            else None
        )
        self._runtime = runtime  # boto3 clients; injected by tests
        self._control = control
        self._lock = threading.Lock()

    @classmethod
    def from_spec(cls, name: str, spec: dict[str, Any], **kwargs: Any) -> BedrockProvider:
        try:
            import boto3  # noqa: F401
        except ImportError as exc:
            raise ValueError(
                "the bedrock backend needs boto3: pip install 'toolloom[bedrock]'"
            ) from exc
        kwargs.pop("headers", None)  # SigV4 requests take no extra headers
        return cls(
            name=name, region=spec.get("region"), profile=spec.get("profile"),
            endpoint_url=spec.get("endpoint_url") or spec.get("base_url"), **kwargs,
        )

    # --- clients -------------------------------------------------------------------

    def _clients(self) -> tuple[Any, Any]:
        with self._lock:
            if self._runtime is None or self._control is None:
                import boto3
                from botocore.config import Config

                session = boto3.Session(profile_name=self.profile)
                region = (self.region or os.environ.get("AWS_REGION")
                          or os.environ.get("AWS_DEFAULT_REGION") or session.region_name)
                if not region:
                    raise ProviderError(
                        f"{self.name}: no AWS region; set AWS_REGION or \"region\" in the "
                        "provider's config", code="bad_request",
                    )
                config = Config(
                    region_name=region, connect_timeout=20, read_timeout=600,
                    retries={"max_attempts": self.max_retries + 1, "mode": "standard"},
                    tcp_keepalive=True,
                )
                extra = {"endpoint_url": self.endpoint_url} if self.endpoint_url else {}
                if self._runtime is None:
                    self._runtime = session.client("bedrock-runtime", config=config, **extra)
                if self._control is None:
                    self._control = session.client("bedrock", config=config)
            return self._runtime, self._control

    # --- capabilities and models ---------------------------------------------------

    def capabilities(self, model: str) -> ModelCaps:
        caps = bedrock_caps(model)
        if self.effort_override is not None:
            return dataclasses.replace(caps, efforts=self.effort_override)
        return caps

    def context_window(self, model: str) -> int | None:
        """The published window (the model list carries none); the gateway asks."""
        return bedrock_context_window(model)

    async def list_models(self) -> list[ModelInfo]:
        return await asyncio.to_thread(self._list_models)

    def _list_models(self) -> list[ModelInfo]:
        try:
            _, control = self._clients()
            summaries = control.list_foundation_models(byOutputModality="TEXT")["modelSummaries"]
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 - botocore's error hierarchy
            raise self._error(exc) from exc
        profiles: list[dict[str, Any]] = []
        try:
            token = None
            while True:
                page = control.list_inference_profiles(
                    typeEquals="SYSTEM_DEFINED", maxResults=1000,
                    **({"nextToken": token} if token else {}),
                )
                profiles += page.get("inferenceProfileSummaries", [])
                token = page.get("nextToken")
                if not token:
                    break
        except Exception:  # noqa: BLE001 - e.g. no bedrock:ListInferenceProfiles permission
            profiles = []  # the on-demand models are still worth listing
        streaming = {
            s["modelId"]: s for s in summaries
            if s.get("responseStreamingSupported") and "TEXT" in s.get("outputModalities", [])
        }
        out: dict[str, ModelInfo] = {}
        for p in profiles:  # cross-region ids (us./eu./global.): what newer models need
            arns = [str(m.get("modelArn", "")) for m in p.get("models", [])]
            underlying = [arn.rsplit("/", 1)[-1] for arn in arns]
            if p.get("status", "ACTIVE") == "ACTIVE" and any(u in streaming for u in underlying):
                pid = p["inferenceProfileId"]
                out[pid] = ModelInfo(
                    id=pid, provider=self.name, label=p.get("inferenceProfileName"),
                    context_window=bedrock_context_window(pid),
                )
        for mid, s in streaming.items():
            if "ON_DEMAND" in s.get("inferenceTypesSupported", []):
                out.setdefault(mid, ModelInfo(id=mid, provider=self.name, label=s.get("modelName"),
                                              context_window=bedrock_context_window(mid)))
        return sorted(out.values(), key=lambda m: m.id)

    # --- streaming -----------------------------------------------------------------

    async def stream(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        effort = self.capabilities(model).clamp(effort)
        # The request is built here, outside the guard: a bug in our own conversion is
        # not a malformed provider response.
        if is_claude(model):
            body = anthropic_payload(
                model=model, system=system, messages=messages, tools=tools,
                max_tokens=max_tokens or claude_max_tokens(model, self.claude_max_tokens),
                effort=effort,
            )
            body["anthropic_version"] = BEDROCK_ANTHROPIC_VERSION
            inner = self._stream_claude(model, body)
        else:
            inner = self._stream_converse(
                model, _converse_request(model, system, messages, tools, max_tokens, effort)
            )
        # aclosing: a stopped turn closes the worker's stream now
        async with aclosing(guard_stream(inner, self.name)) as events:
            async for event in events:
                yield event

    async def _stream_claude(self, model: str, body: dict[str, Any]):
        def call(runtime: Any) -> Iterable[dict[str, Any]]:
            response = runtime.invoke_model_with_response_stream(
                modelId=model, body=json.dumps(body),
                contentType="application/json", accept="application/json",
            )
            return response["body"]

        async def frames() -> AsyncIterator[tuple[str, dict[str, Any]]]:
            async with aclosing(self._events(call)) as events:
                async for event in events:
                    chunk = event.get("chunk")
                    if chunk and chunk.get("bytes"):
                        try:
                            frame = json.loads(chunk["bytes"])
                        except (ValueError, TypeError) as exc:  # incl. UnicodeDecodeError
                            raise ProviderError(
                                f"{self.name}: malformed stream chunk: {exc}",
                                retryable=True, code="provider",
                            ) from exc
                        if isinstance(frame, dict):
                            yield frame.get("type", ""), frame

        # aclosing: the assembler stops at message_stop, and the worker thread's stream
        # must be closed then, not whenever the generator is garbage-collected
        async with aclosing(frames()) as source:
            async for event in assemble_stream(source, name=self.name, model=model):
                yield event

    async def _stream_converse(self, model: str, request: dict[str, Any]):
        def call(runtime: Any) -> Iterable[dict[str, Any]]:
            return runtime.converse_stream(**request)["stream"]

        blocks: dict[int, dict[str, Any]] = {}
        usage, stop = Usage(), None
        async with aclosing(self._events(call)) as events:
            async for event in events:
                if "contentBlockStart" in event:
                    start = event["contentBlockStart"]
                    tool = (start.get("start") or {}).get("toolUse")
                    idx = int(start.get("contentBlockIndex", 0))
                    if tool:
                        call_id, name = tool.get("toolUseId", ""), tool.get("name", "")
                        blocks[idx] = {"type": "tool", "id": call_id, "name": name, "json": ""}
                        yield ToolCallDelta(index=idx, id=call_id, name=name)
                elif "contentBlockDelta" in event:
                    frame = event["contentBlockDelta"]
                    idx = int(frame.get("contentBlockIndex", 0))
                    delta = frame.get("delta") or {}
                    if "text" in delta:
                        block = blocks.setdefault(idx, {"type": "text", "text": ""})
                        block["text"] = block.get("text", "") + delta["text"]
                        yield TextDelta(delta["text"])
                    elif "toolUse" in delta:
                        block = blocks.setdefault(
                            idx, {"type": "tool", "id": "", "name": "", "json": ""}
                        )
                        block["json"] += (delta["toolUse"] or {}).get("input", "")
                    elif "reasoningContent" in delta:
                        block = blocks.setdefault(idx, {"type": "reasoning", "text": ""})
                        reasoning = delta["reasoningContent"] or {}
                        if reasoning.get("text"):
                            block["text"] = block.get("text", "") + reasoning["text"]
                            yield ReasoningDelta(reasoning["text"])
                        if reasoning.get("signature"):
                            block["signature"] = block.get("signature", "") + reasoning["signature"]
                elif "messageStop" in event:
                    reason = event["messageStop"].get("stopReason") or "end_turn"
                    stop = _STOP.get(reason, reason)
                elif "metadata" in event:
                    u = event["metadata"].get("usage") or {}
                    usage = Usage(
                        input_tokens=int(u.get("inputTokens") or 0),
                        output_tokens=int(u.get("outputTokens") or 0),
                        cache_read_tokens=int(u.get("cacheReadInputTokens") or 0),
                        cache_write_tokens=int(u.get("cacheWriteInputTokens") or 0),
                    )
        if stop is None:
            raise ProviderError(f"{self.name}: stream ended before the message finished",
                                retryable=True, code="connection")
        text, reasoning, calls, raw = [], [], [], []
        for _, block in sorted(blocks.items()):
            if block["type"] == "text":
                text.append(block["text"])
                raw.append({"text": block["text"]})
            elif block["type"] == "reasoning":
                reasoning.append(block.get("text", ""))
                item: dict[str, Any] = {"text": block.get("text", "")}
                if block.get("signature"):
                    item["signature"] = block["signature"]
                raw.append({"reasoningContent": {"reasoningText": item}})
            else:
                args = parse_json_args(block["json"])
                calls.append(ToolCall(id=block["id"], name=block["name"], arguments=args))
                raw.append({"toolUse": {"toolUseId": block["id"], "name": block["name"],
                                        "input": args}})
        message = Message(
            role="assistant", content="".join(text), tool_calls=calls,
            reasoning="".join(reasoning) or None,
            raw={"converse": raw} if raw else None,
            usage=usage, stop_reason=stop, model=model,
        )
        yield Completion(message=message, stop_reason=stop, usage=usage)

    async def _events(
        self, call: Callable[[Any], Iterable[dict[str, Any]]]
    ) -> AsyncIterator[dict[str, Any]]:
        """Run a blocking boto3 stream in a thread and yield its events here."""
        try:
            runtime, _ = await asyncio.to_thread(self._clients)
        except Exception as exc:  # noqa: BLE001 - e.g. ProfileNotFound: a bad AWS_PROFILE
            raise self._error(exc) from exc
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        stopped = threading.Event()
        holder: dict[str, Any] = {}

        def put(item: tuple[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # the loop is gone (the process is shutting down)
                pass

        def worker() -> None:
            try:
                stream = call(runtime)
                holder["stream"] = stream
                for event in stream:
                    if stopped.is_set():
                        break
                    put(("event", event))
            except BaseException as exc:  # noqa: BLE001 - handed to the event loop
                if not stopped.is_set():
                    put(("error", exc))
            finally:
                _close(holder.get("stream"))
                put(("end", None))

        threading.Thread(target=worker, name=f"{self.name}-stream", daemon=True).start()
        try:
            while True:
                kind, value = await queue.get()
                if kind == "event":
                    yield value
                elif kind == "error":
                    raise self._error(value) from value
                else:
                    return
        finally:
            stopped.set()
            _close(holder.get("stream"))  # unblocks the worker's read

    def _error(self, exc: BaseException) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        kind = type(exc).__name__
        response = getattr(exc, "response", None)
        if isinstance(response, dict) and "Error" in response:
            code = str(response["Error"].get("Code") or kind)
            # errors inside the event stream name their type in lowerCamel
            # (throttlingException); HTTP errors in UpperCamel (ThrottlingException)
            code = code[:1].upper() + code[1:]
            text = str(response["Error"].get("Message") or exc)
            status, retryable = _ERRORS.get(code, (None, False))
            status = status or response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            hint = ""
            if code in ("ExpiredTokenException", "ExpiredToken"):
                hint = "; the AWS session credentials expired: sign in again and retry"
            elif code == "AccessDeniedException":
                hint = "; this AWS identity may not use this model (check Bedrock model access)"
            not_found = code == "ValidationException" and "model identifier is invalid" in text
            return ProviderError(
                f"{self.name} {code}: {text}{hint}", status=status, retryable=retryable,
                code="not_found" if not_found else None,
            )
        if kind in ("NoCredentialsError", "PartialCredentialsError", "TokenRetrievalError",
                    "SSOTokenLoadError", "UnauthorizedSSOTokenError", "ProfileNotFound"):
            return ProviderError(
                f"{self.name}: no usable AWS credentials ({exc}); configure them with "
                "`aws configure`, `aws sso login`, AWS_PROFILE or AWS_ACCESS_KEY_ID", code="auth",
            )
        if kind == "NoRegionError":
            return ProviderError(f"{self.name}: no AWS region; set AWS_REGION", code="bad_request")
        # e.g. ProxyConnectionError names the proxy URL, which may carry user:password@
        text = re.sub(r"(//)[^/@\s\"']+@", r"\1***@", str(exc))
        return ProviderError(f"{self.name}: {kind}: {text}", retryable=True, code="connection")

    async def aclose(self) -> None:
        for client in (self._runtime, self._control):
            close = getattr(client, "close", None)
            if close:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        self._runtime = self._control = None


def _close(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if close:
        try:
            close()
        except Exception:  # noqa: BLE001 - already closed or mid-read
            pass


# --- Converse wire format --------------------------------------------------------------


def _image(image: Image) -> dict[str, Any]:
    fmt = image.media_type.split("/", 1)[-1].replace("jpg", "jpeg")
    return {"image": {"format": fmt, "source": {"bytes": base64.b64decode(image.data)}}}


def _converse_request(
    model: str, system: str, messages: list[Message], tools: list[ToolSpec],
    max_tokens: int | None, effort: str | None,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "modelId": model,
        "messages": to_converse_messages(messages, model=model, with_tools=bool(tools)),
    }
    if system:
        request["system"] = [{"text": system}]
    # without maxTokens some models stop after a few hundred tokens
    request["inferenceConfig"] = {"maxTokens": max_tokens or converse_max_tokens(model)}
    if tools:
        request["toolConfig"] = {"tools": [
            {"toolSpec": {"name": t.name, "description": t.description or t.name,
                          "inputSchema": {"json": t.input_schema}}}
            for t in tools
        ]}
    if effort:
        request["additionalModelRequestFields"] = {"reasoning_effort": effort}
    return request


def to_converse_messages(
    messages: list[Message], *, model: str, with_tools: bool = True
) -> list[dict[str, Any]]:
    """Neutral messages -> Converse messages. Converse rejects tool blocks when the
    request has no toolConfig (a summary or title request), so then they become text."""
    out: list[dict[str, Any]] = []

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if out and out[-1]["role"] == role:  # Converse wants user/assistant alternation
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        if m.role == "user":
            parts = [{"text": m.content}] if m.content.strip() else []  # no blank blocks
            push("user", parts + [_image(i) for i in m.images] or [{"text": "(empty)"}])
        elif m.role == "tool":
            body = m.content if m.content.strip() else ("(image)" if m.images else "(no output)")
            if not with_tools:
                push("user", [{"text": f"[result of {m.name or 'tool'}]\n{body}"}])
                continue
            push("user", [{"toolResult": {
                "toolUseId": m.tool_call_id or "",
                "content": [{"text": body}] + [_image(i) for i in m.images],
                "status": "error" if m.is_error else "success",
            }}])
        elif m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            replay = (m.raw or {}).get("converse")
            if replay and m.model == model and with_tools:
                # the same model's own blocks, reasoning signatures included
                blocks = [dict(b) for b in replay if not ("text" in b and not b["text"].strip())]
            else:
                if m.content.strip():
                    blocks.append({"text": m.content})
                for c in m.tool_calls:
                    if with_tools:
                        blocks.append({"toolUse": {"toolUseId": c.id, "name": c.name,
                                                   "input": c.arguments}})
                    else:
                        blocks.append({"text": f"[called {c.name} with {json.dumps(c.arguments)}]"})
            push("assistant", blocks or [{"text": "(empty)"}])
    return out

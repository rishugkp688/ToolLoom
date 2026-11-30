"""Provider adapters, exercised against mocked HTTP/SSE wire frames."""

from __future__ import annotations

import json

import httpx
import pytest

from toolloom.llm.anthropic import AnthropicProvider, to_anthropic_messages
from toolloom.llm.fake import FakeProvider
from toolloom.llm.gateway import CommandCodeProvider, Gateway
from toolloom.llm.openai import OpenAIProvider, to_openai_messages
from toolloom.llm.types import (
    Completion,
    Message,
    ProviderError,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    ToolSpec,
)


def sse(*frames: dict | str) -> bytes:
    out = []
    for f in frames:
        if isinstance(f, tuple):
            out.append(f"event: {f[0]}\ndata: {json.dumps(f[1])}\n\n")
        else:
            out.append(f"data: {f if isinstance(f, str) else json.dumps(f)}\n\n")
    return "".join(out).encode()


def client(body: bytes, status: int = 200, seen: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, content=body, headers={"content-type": "text/event-stream"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def run(provider, **kw):
    return [e async for e in provider.stream(
        model=kw.get("model", "m"), system="sys", messages=[Message(role="user", content="hi")],
        tools=[ToolSpec("read", "Read", {"type": "object"})])]


async def test_openai_stream_text_reasoning_and_fragmented_tool_call():
    body = sse(
        {"choices": [{"delta": {"reasoning_content": "think "}}]},
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_1", "function": {"name": "read", "arguments": "{\"pa"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "th\": \"a.py\"}"}}]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 7,
                                  "prompt_tokens_details": {"cached_tokens": 40}}},
        "[DONE]",
    )
    seen: list = []
    p = OpenAIProvider(name="t", base_url="http://x/v1", api_key="KEY", client=client(body, seen=seen))
    events = await run(p)
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Hel", "lo"]
    assert any(isinstance(e, ReasoningDelta) for e in events)
    done = events[-1]
    assert isinstance(done, Completion)
    assert done.stop_reason == "tool_use"
    assert done.message.tool_calls == [ToolCall("call_1", "read", {"path": "a.py"})]
    assert done.message.reasoning == "think "
    assert done.usage.input_tokens == 60 and done.usage.cache_read_tokens == 40
    assert done.usage.context_tokens == 100
    sent = json.loads(seen[0].content)
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert sent["tools"][0]["function"]["name"] == "read"
    assert seen[0].headers["authorization"] == "Bearer KEY"


async def test_openai_http_error_is_redacted_and_typed():
    p = OpenAIProvider(name="t", base_url="http://x", api_key="SECRET",
                       client=client(b'{"error":"context length exceeded SECRET"}', 400))
    try:
        await run(p)
    except ProviderError as exc:
        assert "SECRET" not in str(exc)
        assert exc.is_context_overflow
    else:
        raise AssertionError("expected ProviderError")


async def test_http_error_codes_and_retryable():
    """An exhausted 503 stays retryable; a 401 is an auth failure nobody should retry."""
    for status, code, retryable in ((401, "auth", False), (503, "server", True)):
        p = OpenAIProvider(name="t", base_url="http://x", api_key="K", max_retries=0,
                           client=client(b'{"error":"nope"}', status))
        with pytest.raises(ProviderError) as info:
            await run(p)
        assert (info.value.code, info.value.retryable) == (code, retryable)


async def test_streamed_errors_are_classified():
    """Errors sent inside the event stream have no status; their type decides."""
    body = b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error"}}\n\n'
    p = AnthropicProvider(name="a", base_url="http://x/v1", api_key="K", client=client(body))
    with pytest.raises(ProviderError) as info:
        await run(p)
    assert (info.value.code, info.value.retryable) == ("server", True)
    # a rate limit that mentions tokens is not a full context window
    limited = ProviderError("t HTTP 429: too many tokens per minute", status=429)
    assert not limited.is_context_overflow and limited.code == "rate_limit"
    too_long = ProviderError("a: prompt is too long", code="bad_request")
    assert too_long.code == "context_overflow"


@pytest.mark.parametrize(("adapter", "partial"), [
    (OpenAIProvider, {"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "function": {"name": "write", "arguments": "{}"}}
    ]}}]}),
    (AnthropicProvider, {"type": "content_block_start", "index": 0,
                         "content_block": {"type": "tool_use", "id": "c1", "name": "write"}}),
])
async def test_incomplete_stream_cannot_complete_a_tool_call(adapter, partial):
    p = adapter(name="test", base_url="http://x", client=client(sse(partial)))
    try:
        with pytest.raises(ProviderError, match="stream ended"):
            await run(p)
    finally:
        await p.aclose()


def test_openai_message_conversion_roundtrip_shape():
    msgs = [
        Message(role="user", content="q"),
        Message(role="assistant", content="", reasoning="r",
                tool_calls=[ToolCall("1", "python", {"code": "1"})]),
        Message(role="tool", tool_call_id="1", name="python", content="1"),
    ]
    out = to_openai_messages("", msgs)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == '{"code": "1"}'
    assert out[1]["reasoning_content"] == "r"
    assert out[2] == {"role": "tool", "tool_call_id": "1", "content": "1"}


async def test_anthropic_stream_thinking_text_tool_use():
    body = sse(
        ("message_start", {"type": "message_start", "message": {"usage": {
            "input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 1}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "thinking", "thinking": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "thinking_delta", "thinking": "hmm"}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "signature_delta", "signature": "sig"}}),
        ("content_block_start", {"type": "content_block_start", "index": 1,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                 "delta": {"type": "text_delta", "text": "ok"}}),
        ("content_block_start", {"type": "content_block_start", "index": 2,
                                 "content_block": {"type": "tool_use", "id": "tu1", "name": "read",
                                                   "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                 "delta": {"type": "input_json_delta", "partial_json": "{\"path\":"}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                 "delta": {"type": "input_json_delta", "partial_json": "\"x\"}"}}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                           "usage": {"output_tokens": 20}}),
        ("message_stop", {"type": "message_stop"}),
    )
    seen: list = []
    p = AnthropicProvider(name="a", base_url="http://x/v1", api_key="K", client=client(body, seen=seen))
    events = await run(p, model="claude-x")
    done = events[-1]
    assert done.message.content == "ok"
    assert done.message.reasoning == "hmm" and done.message.reasoning_signature == "sig"
    assert done.message.tool_calls == [ToolCall("tu1", "read", {"path": "x"})]
    assert done.usage.context_tokens == 100 and done.usage.output_tokens == 20
    assert seen[0].headers["x-api-key"] == "K"
    assert seen[0].url.path == "/v1/messages"


def test_anthropic_conversion_merges_tool_results_into_one_user_turn():
    msgs = [
        Message(role="user", content="q"),
        Message(role="assistant", tool_calls=[ToolCall("a", "read", {}), ToolCall("b", "read", {})]),
        Message(role="tool", tool_call_id="a", content="1"),
        Message(role="tool", tool_call_id="b", content="2", is_error=True),
        Message(role="user", content="next"),
    ]
    out = to_anthropic_messages(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    kinds = [b["type"] for b in out[2]["content"]]
    assert kinds == ["tool_result", "tool_result", "text"]
    assert out[2]["content"][1]["is_error"] is True


def test_commandcode_routes_claude_to_messages_api():
    cc = CommandCodeProvider(name="commandcode", base_url="http://x", api_key="k")
    assert cc._pick("anthropic/claude-sonnet") is cc.anthropic
    assert cc._pick("deepseek/deepseek-v4-flash") is cc.openai


async def test_gateway_resolves_provider_prefix_and_context_window():
    a, b = FakeProvider(context_window=1234), FakeProvider()
    b.name = "local"
    gw = Gateway({"fake": a, "local": b}, default_provider="fake", default_model="fake")
    assert gw.resolve("local:qwen3:8b") == (b, "qwen3:8b")
    assert gw.resolve("deepseek/x") == (a, "deepseek/x")
    assert gw.resolve(None) == (a, "fake")
    assert await gw.context_window("fake") == 1234
    # a configured window matches the model however it is spelled
    gw = Gateway({"fake": a, "local": b}, default_provider="fake", default_model="fake",
                 context_windows={"fake:m1": 111, "m2": 222, "local:m3": 333})
    assert await gw.context_window("m1") == 111
    assert await gw.context_window("fake:m2") == 222
    assert await gw.context_window("local:m3") == 333
    refs = {m.id for m in await gw.list_models()}
    assert refs == {"fake", "local:fake"}

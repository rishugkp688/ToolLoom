"""Fixes from the review of the LLM layer, config and certificates. Offline."""

from __future__ import annotations

import json
import threading

import pytest
from botocore.exceptions import EventStreamError

from toolloom.config import BUILTIN_MODEL, load_config, select_backend
from toolloom.llm.anthropic import (
    AnthropicProvider,
    assemble_stream,
    claude_generation,
    claude_max_tokens,
    to_anthropic_messages,
)
from toolloom.llm.bedrock import BedrockProvider
from toolloom.llm.gateway import DEFAULT_CONTEXT_WINDOW, Gateway
from toolloom.llm.types import Message, ProviderError

BEDROCK_DEFAULT = "us.anthropic.claude-opus-5-5"


class Stream(list):
    closed = False

    def close(self):
        self.closed = True


class Runtime:
    def __init__(self, events=None, stream=None):
        self.events, self.calls, self.stream = events or [], [], stream

    def _respond(self):
        if self.stream is None:
            self.stream = Stream(self.events)
        return self.stream

    def invoke_model_with_response_stream(self, **kwargs):
        self.calls.append(kwargs)
        return {"body": self._respond()}

    def converse_stream(self, **kwargs):
        self.calls.append(kwargs)
        return {"stream": self._respond()}


class Control:
    def __init__(self, profiles_fail=False):
        self.profiles_fail = profiles_fail

    def list_foundation_models(self, **_):
        return {"modelSummaries": [
            {"modelId": "amazon.nova-pro-v1:0", "modelName": "Nova Pro", "outputModalities": ["TEXT"],
             "responseStreamingSupported": True, "inferenceTypesSupported": ["ON_DEMAND"]},
        ]}

    def list_inference_profiles(self, **_):
        if self.profiles_fail:
            raise RuntimeError("AccessDeniedException: not allowed to list profiles")
        return {"inferenceProfileSummaries": []}


def bedrock(runtime=None, control=None):
    return BedrockProvider(name="bedrock", runtime=runtime or Runtime(), control=control or Control())


async def drain(stream):
    return [event async for event in stream]


def user(text="hi"):
    return [Message(role="user", content=text)]


# 1. mid-stream Bedrock errors use lowerCamel codes


def test_event_stream_throttle_is_a_retryable_rate_limit():
    exc = EventStreamError({"Error": {"Code": "throttlingException",
                                      "Message": "Too many tokens, please wait before trying again."}},
                           "InvokeModelWithResponseStream")
    err = bedrock()._error(exc)
    assert err.retryable and err.status == 429
    assert not err.is_context_overflow and err.code == "rate_limit"
    for code, status in (("modelStreamErrorException", 500), ("internalServerException", 500),
                         ("serviceUnavailableException", 503), ("modelTimeoutException", 408)):
        err = bedrock()._error(EventStreamError({"Error": {"Code": code, "Message": "x"}}, "Op"))
        assert (err.status, err.retryable) == (status, True)
    bad = EventStreamError({"Error": {"Code": "validationException",
                                      "Message": "The provided model identifier is invalid."}}, "Op")
    err = bedrock()._error(bad)
    assert err.status == 400 and not err.retryable and err.code == "not_found"


# 2. one rule for the default model


def _config(tmp_path, monkeypatch, file=None, **env):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    if file is not None:
        (home / "config.json").write_text(json.dumps(file), encoding="utf-8")
    monkeypatch.setenv("TOOLLOOM_HOME", str(home))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return load_config(tmp_path)


def test_no_settings_use_the_builtin_model(tmp_path, monkeypatch):
    cfg = _config(tmp_path, monkeypatch)
    assert (cfg.default_provider, cfg.model) == ("commandcode", BUILTIN_MODEL)


def test_env_backend_other_than_config_json_uses_its_default_model(tmp_path, monkeypatch):
    cfg = _config(tmp_path, monkeypatch, {"model": "deepseek/x"}, TOOLLOOM_PROVIDER="bedrock")
    assert (cfg.default_provider, cfg.model) == ("bedrock", BEDROCK_DEFAULT)


def test_config_json_backend_uses_config_model_else_backend_default(tmp_path, monkeypatch):
    cfg = _config(tmp_path, monkeypatch, {"default_provider": "bedrock"})
    assert cfg.model == BEDROCK_DEFAULT
    cfg = _config(tmp_path, monkeypatch, {"default_provider": "bedrock", "model": "eu.y"})
    assert cfg.model == "eu.y"
    # the same backend named again in the environment is still config.json's choice
    cfg = _config(tmp_path, monkeypatch, {"default_provider": "bedrock", "model": "eu.y"},
                  TOOLLOOM_PROVIDER="bedrock")
    assert cfg.model == "eu.y"


def test_commandcode_model_counts_only_on_commandcode(tmp_path, monkeypatch):
    cfg = _config(tmp_path, monkeypatch, COMMANDCODE_MODEL="cc/m", TOOLLOOM_PROVIDER="bedrock")
    assert cfg.model == BEDROCK_DEFAULT
    select_backend(cfg, "commandcode")  # -b commandcode
    assert (cfg.default_provider, cfg.model) == ("commandcode", "cc/m")
    monkeypatch.setenv("TOOLLOOM_MODEL", "t/m")  # explicit everywhere
    select_backend(cfg, "bedrock")
    assert cfg.model == "t/m"


def test_cli_backend_flag_uses_the_same_rule(tmp_path, monkeypatch):
    from toolloom import __main__ as entry
    from toolloom.interfaces import cli

    seen = {}

    def fake_run_cli(config, **kwargs):
        seen["config"], seen["model"] = config, kwargs["model"]
        return 0

    monkeypatch.setattr(cli, "run_cli", fake_run_cli)
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"default_provider": "bedrock", "model": "eu.y"}))
    monkeypatch.setenv("TOOLLOOM_HOME", str(home))
    entry.main(["-C", str(tmp_path), "-b", "commandcode", "-p", "x"])
    assert (seen["config"].default_provider, seen["config"].model) == ("commandcode", BUILTIN_MODEL)
    entry.main(["-C", str(tmp_path), "-b", "bedrock", "-p", "x"])
    assert seen["config"].model == "eu.y"  # config.json's own backend: its model
    entry.main(["-C", str(tmp_path), "-b", "ollama", "-m", "qwen3:8b", "-p", "x"])
    assert seen["model"] == "qwen3:8b" and seen["config"].default_provider == "ollama"


# 3. unsigned thinking is not replayed


def test_unsigned_thinking_blocks_are_dropped_on_replay():
    reply = Message(role="assistant", content="ok", raw={"anthropic": [
        {"type": "thinking", "thinking": "unsigned"},
        {"type": "thinking", "thinking": "signed", "signature": "s"},
        {"type": "redacted_thinking", "data": "abc"},
        {"type": "text", "text": "ok"},
    ]})
    out = to_anthropic_messages([Message(role="user", content="q"), reply])
    types = [(b["type"], b.get("thinking")) for b in out[1]["content"]]
    assert types == [("thinking", "signed"), ("redacted_thinking", None), ("text", None)]


# 4. adapter-known context windows; profile listing may fail on its own


async def test_gateway_asks_the_provider_for_its_context_window():
    gw = Gateway({"bedrock": bedrock()}, default_provider="bedrock", default_model="x")
    assert await gw.context_window("us.anthropic.claude-sonnet-4-5") == 200_000
    assert await gw.context_window("amazon.nova-pro-v1:0") == 300_000
    assert await gw.context_window("some.unknown-model") == DEFAULT_CONTEXT_WINDOW


async def test_bedrock_lists_models_when_profiles_cannot_be_listed():
    models = await bedrock(control=Control(profiles_fail=True)).list_models()
    assert [m.id for m in models] == ["amazon.nova-pro-v1:0"]


# 5. a stopped turn closes the boto3 stream at once


class BlockingStream:
    """One event, then blocks the reading thread until closed."""

    def __init__(self, first):
        self.first, self.closed, self._released = first, False, threading.Event()

    def __iter__(self):
        yield self.first
        self._released.wait(10)

    def close(self):
        self.closed = True
        self._released.set()


async def test_closing_the_stream_closes_the_worker_stream():
    stream = BlockingStream({"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hi"}}})
    outer = bedrock(Runtime(stream=stream)).stream(
        model="amazon.nova-pro-v1:0", system="", messages=user(), tools=[])
    first = await outer.__anext__()
    assert first.text == "hi"
    await outer.aclose()
    assert stream.closed


# 6. malformed frames are provider errors


async def test_malformed_bedrock_chunk_is_a_retryable_provider_error():
    runtime = Runtime([{"chunk": {"bytes": b"{not json"}}])
    with pytest.raises(ProviderError) as info:
        await drain(bedrock(runtime).stream(model=BEDROCK_DEFAULT, system="", messages=user(), tools=[]))
    assert info.value.retryable and info.value.code == "provider"


async def test_frame_without_an_index_is_a_retryable_provider_error():
    async def frames():
        yield "content_block_delta", {"type": "content_block_delta",
                                      "delta": {"type": "text_delta", "text": "x"}}

    with pytest.raises(ProviderError) as info:
        await drain(assemble_stream(frames(), name="a", model="claude-opus-4-7"))
    assert info.value.retryable and info.value.code == "provider"


# 7 and 8. old Claude ids and their output limits


@pytest.mark.parametrize("model", ["claude-v2", "claude-v2:1", "claude-instant-v1",
                                   "anthropic.claude-v2", "anthropic.claude-v2:1",
                                   "anthropic.claude-instant-v1"])
def test_claude_2_ids_are_generation_2(model):
    assert claude_generation(model) == (2, 0)


@pytest.mark.parametrize(("model", "limit"), [
    ("anthropic.claude-3-haiku-20240307-v1:0", 4096),
    ("claude-3-opus-20240229", 4096),
    ("anthropic.claude-v2:1", 4096),
    ("us.anthropic.claude-3-5-sonnet-20241022-v2:0", 8192),
    ("claude-3-5-haiku-latest", 8192),
    ("claude-3-7-sonnet-20250219", 32000),
    ("claude-sonnet-4-5", 32000),
    ("kimi-k2", 32000),  # not Claude, on a Messages-compatible API
])
def test_default_max_tokens_follow_the_model(model, limit):
    assert claude_max_tokens(model) == limit


async def test_anthropic_and_bedrock_send_the_model_limit():
    import httpx

    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        body = b'data: {"type": "message_stop"}\n\n'
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    p = AnthropicProvider(name="a", base_url="http://x/v1", api_key="K",
                          client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    await drain(p.stream(model="claude-3-haiku-20240307", system="", messages=user(), tools=[]))
    assert seen[0]["max_tokens"] == 4096
    runtime = Runtime([{"chunk": {"bytes": json.dumps({"type": "message_stop"}).encode()}}])
    await drain(bedrock(runtime).stream(model="anthropic.claude-3-5-sonnet-20240620-v1:0",
                                        system="", messages=user(), tools=[]))
    assert json.loads(runtime.calls[0]["body"])["max_tokens"] == 8192


# 9. Converse always names maxTokens


async def test_converse_sends_a_default_max_tokens():
    events = [{"messageStop": {"stopReason": "end_turn"}}]
    for model, limit in (("amazon.nova-pro-v1:0", 8192), ("meta.llama3-70b-instruct-v1:0", 2048)):
        runtime = Runtime(list(events))
        await drain(bedrock(runtime).stream(model=model, system="", messages=user(), tools=[]))
        assert runtime.calls[0]["inferenceConfig"] == {"maxTokens": limit}


# 10. context overflow markers


@pytest.mark.parametrize(("message", "status", "overflow"), [
    ("Invalid 'tools[0].function.description': string too long", 400, False),
    ("Too many tokens, please wait before trying again.", 400, False),
    ("Too many tokens, please wait before trying again.", None, False),
    ("too many tokens per minute", 429, False),
    ("prompt is too long: 210000 tokens > 200000 maximum", 400, True),
    ("Input is too long for requested model.", 400, True),
    ("This model's maximum context length is 128000 tokens", 400, True),
    ("context_length_exceeded", 400, True),
    ("too many tokens in the request", 400, True),
])
def test_context_overflow_markers(message, status, overflow):
    assert ProviderError(message, status=status).is_context_overflow is overflow

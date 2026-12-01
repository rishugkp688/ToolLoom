"""Reasoning effort: wire formats, the agent, sessions, config and every interface."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp.shared.memory import create_connected_server_and_client_session

from toolloom.config import load_config
from toolloom.interfaces.cli import CLI
from toolloom.interfaces.mcp_agent import create_agent_server
from toolloom.interfaces.web.server import create_app
from toolloom.llm.anthropic import (
    AnthropicProvider,
    claude_caps,
    thinking_config,
    to_anthropic_messages,
)
from toolloom.llm.commandcode import CommandCodeProvider
from toolloom.llm.gateway import Gateway, build_provider
from toolloom.llm.openai import OpenAIProvider
from toolloom.llm.types import EFFORTS, Message, ModelCaps, check_effort

from .conftest import collect
from .test_providers import client, run, sse


def test_check_effort():
    assert check_effort(None) is None and check_effort("default") is None
    assert check_effort(" High ") == "high"
    with pytest.raises(ValueError, match="one of"):
        check_effort("extreme")


async def _sent(provider_cls, body, effort):
    seen: list = []
    p = provider_cls(name="t", base_url="http://x/v1", api_key="K", client=client(body, seen=seen))
    [e async for e in p.stream(model="m", system="s", messages=[], tools=[], effort=effort)]
    return json.loads(seen[0].content)


async def test_effort_on_the_wire():
    openai_body = sse({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}, "[DONE]")
    anthropic_body = sse(("message_stop", {"type": "message_stop"}))
    assert (await _sent(OpenAIProvider, openai_body, "high"))["reasoning_effort"] == "high"
    assert "reasoning_effort" not in await _sent(OpenAIProvider, openai_body, None)
    sent = await _sent(AnthropicProvider, anthropic_body, "xhigh")
    assert sent["output_config"] == {"effort": "xhigh"}
    assert "output_config" not in await _sent(AnthropicProvider, anthropic_body, None)
    # existing call sites without effort keep working
    p = OpenAIProvider(name="t", base_url="http://x/v1", client=client(openai_body))
    assert (await run(p))[-1].message.content == "x"


async def test_session_effort_reaches_the_provider_and_persists(make_runtime, workspace):
    rt = make_runtime(["a", "b"])
    live = await rt.open(workspace=workspace, effort="low")
    await collect(live.run("one"))
    assert rt.fake.requests[-1]["effort"] == "low"
    assert live.info()["effort"] == "low"
    assert live.set_effort("default") is None
    await collect(live.run("two"))
    assert rt.fake.requests[-1]["effort"] is None
    live.set_effort("max")
    with pytest.raises(ValueError):
        live.set_effort("huge")
    sid = live.id
    await rt.close_session(sid)
    assert (await rt.open(sid)).agent.effort == "max"  # saved in the session's metadata
    await rt.aclose()


async def test_config_default_effort(make_runtime, workspace, tmp_path, monkeypatch):
    home = tmp_path / "cfg-home"
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"effort": "medium"}))
    monkeypatch.setenv("TOOLLOOM_HOME", str(home))
    monkeypatch.delenv("TOOLLOOM_EFFORT", raising=False)
    assert load_config(workspace).effort == "medium"
    monkeypatch.setenv("TOOLLOOM_EFFORT", "high")
    cfg = load_config(workspace)
    assert cfg.effort == "high"
    monkeypatch.setenv("TOOLLOOM_EFFORT", "nope")
    with pytest.raises(SystemExit):
        load_config(workspace)

    cfg.home = tmp_path / "rt-home"
    rt = make_runtime(config=cfg)
    assert (await rt.open(workspace=workspace)).agent.effort == "high"
    await rt.aclose()


async def test_cli_effort_flag_and_command(make_runtime, workspace, capsys):
    rt = make_runtime()
    cli = CLI(rt, workspace=workspace, model=None, confirm=False, effort="high")
    await cli.open()
    assert cli.live.agent.effort == "high"
    await cli.command("/effort low")
    assert cli.live.agent.effort == "low"
    await cli.command("/effort silly")
    assert cli.live.agent.effort == "low" and "one of" in capsys.readouterr().out
    await cli.command("/new")
    assert cli.live.agent.effort == "low"  # the chosen level carries over
    await rt.aclose()


async def test_runtime_explicit_default_overrides_config_on_create_and_resume(make_runtime, workspace):
    rt = make_runtime()
    rt.config.effort = "high"
    try:
        live = await rt.open(workspace=workspace, effort="default")
        assert live.agent.effort is None
        await collect(live.run("hi"))
        assert (await rt.open(live.id, effort="low")).agent.effort == "low"
        await rt.close_session(live.id)
        assert (await rt.open(live.id, effort="default")).agent.effort is None
    finally:
        await rt.aclose()


def test_web_effort(make_runtime, workspace):
    rt = make_runtime(["ok"])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as web:
        cfg = web.get("/api/config").json()
        assert cfg["efforts"] == ["low", "medium", "high", "xhigh", "max"]
        info = web.post("/api/sessions", json={"workspace": str(workspace), "effort": "high"}).json()
        assert info["effort"] == "high"
        sid = info["id"]
        res = web.post(f"/api/sessions/{sid}/effort", json={"effort": "xhigh"}).json()
        assert res["effort"] == "xhigh" and res["effective_effort"] == "xhigh"
        assert web.get("/api/models").json()[0]["efforts"] == cfg["efforts"]
        assert web.get(f"/api/sessions/{sid}").json()["effort"] == "xhigh"
        assert web.post(f"/api/sessions/{sid}/effort", json={"effort": "loud"}).status_code == 422
        res = web.post(f"/api/sessions/{sid}/effort", json={"effort": None}).json()
        assert res["effort"] is None and res["effective_effort"] is None
        bad = web.post("/api/sessions", json={"workspace": str(workspace), "effort": "?"})
        assert bad.status_code == 422


async def test_delegate_effort(make_runtime, workspace):
    rt = make_runtime(["done"])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as mcp_client:
        result = await mcp_client.call_tool("delegate", {"task": "t", "effort": "low"})
        assert not result.isError
        assert rt.fake.requests[-1]["effort"] == "low"
        sid = next(line.split()[1] for line in result.content[0].text.splitlines()
                   if line.startswith("session_id:"))
        bad = await mcp_client.call_tool("delegate", {"task": "t", "effort": "turbo"})
        assert bad.isError and len(rt.live) == 1  # rejected before opening a session
        rt.fake.queue("again")
        await mcp_client.call_tool("delegate", {"task": "t", "session_id": sid,
                                                "effort": "default"})
        assert rt.fake.requests[-1]["effort"] is None and rt.live[sid].agent.effort is None
    await rt.aclose()


def test_claude_effort_levels_and_thinking_by_generation():
    assert claude_caps("claude-opus-5-5").efforts == EFFORTS
    assert claude_caps("claude-fable-5-2").efforts == EFFORTS
    assert claude_caps("claude-opus-4-7").efforts == EFFORTS
    assert claude_caps("claude-sonnet-4-6").efforts == ("low", "medium", "high", "max")
    assert claude_caps("claude-opus-4-5").efforts == ("low", "medium", "high")
    assert claude_caps("claude-haiku-4-5-20251001").efforts == ()
    assert claude_caps("claude-3-5-sonnet-20241022").efforts == ()
    assert claude_caps("anthropic/claude-sonnet-7").efforts == EFFORTS  # unknown future: newest
    assert thinking_config("claude-haiku-5-5") == {"type": "adaptive", "display": "summarized"}
    assert thinking_config("claude-sonnet-4-6") == {"type": "adaptive"}  # summarizes already
    assert thinking_config("claude-haiku-4-5-20251001") is None
    # Other models on a Messages-compatible API get no Claude-only settings
    assert claude_caps("z-ai/glm-5.3-flash").efforts == () and thinking_config("kimi-k3") is None


def test_clamp_picks_the_nearest_supported_level_below():
    caps = ModelCaps(efforts=("low", "medium", "high", "max"))
    assert caps.clamp("xhigh") == "high" and caps.clamp("max") == "max"
    assert ModelCaps(efforts=("medium", "high")).clamp("low") == "medium"
    assert ModelCaps(efforts=()).clamp("high") is None and caps.clamp(None) is None


async def test_anthropic_sends_readable_thinking_and_only_supported_effort():
    body = sse(("message_stop", {"type": "message_stop"}))

    async def sent(model, effort):
        seen: list = []
        p = AnthropicProvider(name="a", base_url="http://x/v1", client=client(body, seen=seen))
        gw = Gateway({"a": p}, default_provider="a", default_model=model)
        [e async for e in gw.stream(model=model, system="s", messages=[], tools=[], effort=effort)]
        return json.loads(seen[0].content)

    new = await sent("claude-opus-5-5", "max")
    assert new["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert new["output_config"] == {"effort": "max"}
    assert (await sent("claude-opus-4-6", "xhigh"))["output_config"] == {"effort": "high"}
    old = await sent("claude-haiku-4-5-20251001", "high")
    assert "thinking" not in old and "output_config" not in old


async def test_anthropic_replays_every_thinking_block_unchanged():
    def block(i, kind, **extra):
        return ("content_block_start", {"type": "content_block_start", "index": i,
                                        "content_block": {"type": kind, **extra}})

    def delta(i, **d):
        return ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": d})

    body = sse(
        block(0, "thinking", thinking=""), delta(0, type="thinking_delta", thinking="plan"),
        delta(0, type="signature_delta", signature="s1"),
        block(1, "text", text=""), delta(1, type="text_delta", text="Reading."),
        block(2, "redacted_thinking", data="opaque"),
        block(3, "thinking", thinking=""), delta(3, type="signature_delta", signature="s2"),
        block(5, "thinking", thinking="unsigned"),  # a non-Claude model's thinking
        block(4, "tool_use", id="tu1", name="read", input={}),
        delta(4, type="input_json_delta", partial_json='{"path": "a"}'),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
    )
    p = AnthropicProvider(name="a", base_url="http://x/v1", client=client(body))
    msg = (await run(p, model="claude-opus-5-5"))[-1].message
    msg = Message.from_dict(json.loads(json.dumps(msg.to_dict())))  # through the session file
    replay = to_anthropic_messages([
        Message(role="user", content="go"), msg,
        Message(role="tool", tool_call_id="tu1", content="x"),
    ])[1]["content"]
    assert replay == [
        {"type": "thinking", "thinking": "plan", "signature": "s1"},
        {"type": "text", "text": "Reading."},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "thinking", "thinking": "", "signature": "s2"},
        {"type": "tool_use", "id": "tu1", "name": "read", "input": {"path": "a"}},
        # unsigned thinking is dropped: no empty signature invented, nothing rejected
    ]
    assert msg.raw["anthropic"][-1] == {"type": "thinking", "thinking": "unsigned"}  # kept


async def test_commandcode_routes_by_supported_endpoints():
    models = {"object": "list", "data": [
        {"id": "z-ai/glm-5.3-flash", "context_length": 200000,
         "supported_endpoints": ["/messages"]},
        {"id": "deepseek/deepseek-v4-flash", "context_length": 1000000,
         "supported_endpoints": ["/chat/completions", "/messages"]},
        {"id": "claude-opus-5-5", "context_length": 1000000, "supported_endpoints": ["/messages"]},
    ]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=models))
    cc = CommandCodeProvider(name="commandcode", base_url="http://x", api_key="k")
    cc.openai._client = httpx.AsyncClient(transport=transport)
    listed = await cc.list_models()
    assert [m.context_window for m in listed] == [200000, 1000000, 1000000]
    assert cc._pick("z-ai/glm-5.3-flash") is cc.anthropic  # no "claude" in its name
    assert cc._pick("deepseek/deepseek-v4-flash") is cc.openai
    assert cc.capabilities("claude-opus-5-5").efforts == EFFORTS
    assert cc.capabilities("deepseek/deepseek-v4-flash").efforts == ("low", "medium", "high")
    await cc.aclose()


async def test_commandcode_loads_endpoints_before_its_first_request():
    models = {"data": [{"id": "z-ai/glm-5.3-flash", "supported_endpoints": ["/messages"]}]}
    seen: list = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json=models)
        assert "output_config" not in json.loads(request.content)
        return httpx.Response(200, content=sse(("message_stop", {"type": "message_stop"})),
                              headers={"content-type": "text/event-stream"})

    cc = CommandCodeProvider(name="commandcode", base_url="http://x", api_key="k")
    cc.openai._client = cc.anthropic._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler))
    gateway = Gateway({"cc": cc}, default_provider="cc", default_model="z-ai/glm-5.3-flash")
    [e async for e in gateway.stream(model=None, system="", messages=[], tools=[], effort="high")]
    assert seen == ["/models", "/messages"]
    await cc.aclose()


def test_provider_config_can_declare_effort_levels():
    p = build_provider("vllm", {"type": "openai", "base_url": "http://x",
                                "efforts": ["low", "medium", "high", "xhigh"]})
    assert p.capabilities("any").efforts == ("low", "medium", "high", "xhigh")
    none = build_provider("plain", {"type": "openai", "base_url": "http://x", "efforts": []})
    assert none.capabilities("any").efforts == ()
    assert build_provider("o", {"type": "openai", "base_url": "http://x"}).capabilities(
        "m").efforts == ("low", "medium", "high")


def test_partial_provider_entry_extends_the_built_in_one(tmp_path, monkeypatch):
    """{"commandcode": {"efforts": [...]}} adds to the built-in entry (type, base_url,
    api_key_env stay), and a project layer extends the global one the same way."""
    from toolloom.core.runtime import build_gateway

    home, ws = tmp_path / "home", tmp_path / "ws"
    (ws / ".toolloom").mkdir(parents=True)
    home.mkdir()
    monkeypatch.setenv("TOOLLOOM_HOME", str(home))
    (home / "config.json").write_text(json.dumps(
        {"providers": {"commandcode": {"efforts": ["low"]}}}))
    (ws / ".toolloom" / "config.json").write_text(json.dumps(
        {"providers": {"commandcode": {"headers": {"X-Test": "1"}}}}))
    cfg = load_config(ws)
    cc = cfg.providers["commandcode"]
    assert cc["type"] == "commandcode" and cc["base_url"].startswith("https://")
    assert cc["efforts"] == ["low"] and cc["headers"] == {"X-Test": "1"}
    assert build_gateway(cfg).capabilities("deepseek/deepseek-v4-flash").efforts == ("low",)

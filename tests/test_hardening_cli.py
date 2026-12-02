"""Hardening of the terminal entry point, config loading, the provider adapters and the
MCP hub: every failure is a clear message (or a failed server), never a traceback or
a hang. Offline: fake transports, fake boto3 clients and tiny stdio servers."""

from __future__ import annotations

import asyncio
import json
import sys
import time

import httpx
import pytest

from toolloom.__main__ import main
from toolloom.config import Config, load_config
from toolloom.interfaces import cli as cli_module
from toolloom.interfaces.cli import run_cli
from toolloom.llm.anthropic import AnthropicProvider
from toolloom.llm.base import error_text
from toolloom.llm.bedrock import BedrockProvider
from toolloom.llm.fake import FakeProvider
from toolloom.llm.gateway import Gateway, build_provider
from toolloom.llm.openai import OpenAIProvider
from toolloom.llm.types import Message, ProviderError, TextDelta
from toolloom.tools.hub import Connection, ServerSpec, _describe

from .conftest import collect, gone, pid_alive, read_pid


def user(text="hi"):
    return [Message(role="user", content=text)]


def write_config(tmp_path, monkeypatch, data) -> None:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data)
    (home / "config.json").write_text(text, encoding="utf-8")
    monkeypatch.setenv("TOOLLOOM_HOME", str(home))


# --- config.json mistakes are one clear line, not a traceback ---------------------------


@pytest.mark.parametrize(("data", "message"), [
    ([], "expected a JSON object"),
    ('"text"', "expected a JSON object"),
    ({"max_steps": "abc"}, "'max_steps': expected a whole number, got 'abc'"),
    ({"max_output_tokens": [1]}, "'max_output_tokens'"),
    ({"port": "x"}, "'port': expected a whole number"),
    ({"providers": []}, "'providers': expected a JSON object"),
    ({"context": []}, "'context': expected a JSON object"),
    ({"context": {"compact_at": "high"}}, "'context.compact_at': expected a number"),
    ({"context_windows": {"m": "big"}}, "'context_windows.m'"),
    ({"mcpServers": []}, "'mcpServers': expected a JSON object"),
    ({"mcpServers": {"a": 5}}, "'mcpServers.a': expected a JSON object"),
    ({"allowed_hosts": 5}, "'allowed_hosts'"),
    ({"model": 5}, "'model': expected a string"),
])
def test_bad_config_values_are_clear_errors(tmp_path, monkeypatch, data, message):
    write_config(tmp_path, monkeypatch, data)
    with pytest.raises(SystemExit) as info:
        load_config(tmp_path)
    assert message in str(info.value.code)


def test_bad_env_numbers_are_clear_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOLLOOM_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TOOLLOOM_PORT", "eighty")
    with pytest.raises(SystemExit, match="TOOLLOOM_PORT"):
        load_config(tmp_path)
    monkeypatch.delenv("TOOLLOOM_PORT")
    monkeypatch.setenv("MODEL_CONTEXT_WINDOW", "lots")
    with pytest.raises(SystemExit, match="MODEL_CONTEXT_WINDOW"):
        load_config(tmp_path)


def test_good_config_values_still_load(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, {
        "max_steps": "50", "max_output_tokens": None, "port": 9000,
        "context": {"compact_at": 0.7, "max_tool_output_chars": 1000, "unknown": "x"},
        "context_windows": {"m": 1000}, "allowed_hosts": "box.lan",
    })
    cfg = load_config(tmp_path)
    assert cfg.agent.max_steps == 50 and cfg.agent.max_output_tokens is None
    assert cfg.port == 9000 and cfg.context.compact_at == 0.7
    assert cfg.context.max_tool_output_chars == 1000
    assert cfg.context_windows == {"m": 1000} and cfg.allowed_hosts == ["box.lan"]


def test_a_project_config_that_is_not_an_object_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOLLOOM_HOME", str(tmp_path / "home"))
    (tmp_path / ".toolloom").mkdir()
    (tmp_path / ".toolloom" / "config.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(SystemExit, match="expected a JSON object"):
        load_config(tmp_path)


def test_bad_provider_specs_are_value_errors(monkeypatch):
    # Runtime skips a provider whose spec raises ValueError (with a warning)
    with pytest.raises(ValueError, match="expected a JSON object"):
        build_provider("x", 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="base_url"):
        build_provider("x", {"type": "openai"})
    with pytest.raises(ValueError, match="unknown type"):
        build_provider("x", {"type": ["openai"]})
    with pytest.raises(ValueError, match="efforts"):
        build_provider("x", {"type": "openai", "base_url": "http://x", "efforts": 5})
    p = build_provider("x", {"type": "openai", "base_url": "http://x", "efforts": "high"})
    assert p.capabilities("m").efforts == ("high",)


def test_unknown_default_provider_names_the_configured_ones():
    with pytest.raises(ValueError, match="configured: fake"):
        Gateway({"fake": FakeProvider()}, default_provider="nope", default_model="m")


def test_cli_with_an_unknown_default_provider_exits_cleanly(tmp_path, capsys):
    cfg = Config(home=tmp_path / "home", default_provider="nope")
    code = run_cli(cfg, workspace=tmp_path, model=None, prompt="hi", resume=None, confirm=False)
    err = capsys.readouterr().err
    assert code == 2 and "default provider 'nope' is not configured" in err
    assert "Traceback" not in err


# --- command line -------------------------------------------------------------------------


def test_a_file_as_workspace_is_a_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TOOLLOOM_HOME", str(tmp_path / "home"))
    target = tmp_path / "file.txt"
    target.write_text("x")
    with pytest.raises(SystemExit) as info:
        main(["-C", str(target), "-p", "hi"])
    assert info.value.code == 2
    assert "is a file, not a folder" in capsys.readouterr().err
    assert not (tmp_path / "home" / "sessions").exists()  # no session was created


def test_verbose_never_turns_on_botocore_debug_logging(tmp_path, monkeypatch):
    # botocore's DEBUG log prints the signed headers, AWS session token included
    import logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(root, "handlers", list(root.handlers))
    monkeypatch.setenv("TOOLLOOM_HOME", str(tmp_path / "home"))
    target = tmp_path / "file.txt"
    target.write_text("x")
    with pytest.raises(SystemExit):
        main(["-v", "-C", str(target), "-p", "hi"])
    assert not logging.getLogger("botocore").isEnabledFor(logging.DEBUG)


def test_one_shot_turn_that_raises_exits_1_with_a_message(
    make_runtime, workspace, monkeypatch, capsys
):
    rt = make_runtime()
    monkeypatch.setattr(cli_module, "Runtime", lambda config: rt)

    async def turn(self, text, images=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli_module.CLI, "turn", turn)
    code = run_cli(rt.config, workspace=workspace, model=None, prompt="hi", resume=None,
                   confirm=False)
    err = capsys.readouterr().err
    assert code == 1 and "error: RuntimeError: boom" in err and "Traceback" not in err


# --- provider errors -----------------------------------------------------------------------


def http(status: int, body: str, content_type="text/html"):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=body.encode(), headers={"content-type": content_type})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


PROXY_PAGE = (
    "<HTML><HEAD><title>Access Denied</title><style>body{color:red}</style></HEAD><BODY>"
    "<center><img src='data:image/png;base64," + "iVBORw0KGgo" * 200 + "'></center>"
    "<p>Your request   was blocked by policy.</p><script>var k='SECRET-KEY';</script></BODY></HTML>"
)


async def test_an_html_error_page_becomes_its_text():
    p = OpenAIProvider(name="cc", base_url="http://x/v1", api_key="SECRET-KEY",
                       client=http(403, PROXY_PAGE), max_retries=0)
    with pytest.raises(ProviderError) as info:
        await collect(p.stream(model="m", system="", messages=user(), tools=[]))
    text = str(info.value)
    assert text == "cc HTTP 403: Access Denied Your request was blocked by policy."
    assert info.value.code == "auth"


async def test_api_key_is_redacted_from_error_bodies():
    body = json.dumps({"error": {"message": "bad key SECRET-KEY"}})
    p = AnthropicProvider(name="a", base_url="http://x/v1", api_key="SECRET-KEY",
                          client=http(401, body, "application/json"), max_retries=0)
    with pytest.raises(ProviderError) as info:
        await collect(p.stream(model="claude-opus-4-7", system="", messages=user(), tools=[]))
    assert "SECRET-KEY" not in str(info.value) and "***" in str(info.value)


def test_error_text_leaves_json_alone():
    assert error_text('{"error": "a < b"}') == '{"error": "a < b"}'


async def test_a_model_list_that_is_not_json_is_a_provider_error():
    p = OpenAIProvider(name="o", base_url="http://x/v1", client=http(200, PROXY_PAGE))
    with pytest.raises(ProviderError, match="did not return JSON: Access Denied"):
        await p.list_models()


async def test_openai_context_overflow_is_mapped():
    body = json.dumps({"error": {"code": "context_length_exceeded",
                                 "message": "This model's maximum context length is 8192 tokens"}})
    p = OpenAIProvider(name="o", base_url="http://x/v1",
                       client=http(400, body, "application/json"), max_retries=0)
    with pytest.raises(ProviderError) as info:
        await collect(p.stream(model="m", system="", messages=user(), tools=[]))
    assert info.value.code == "context_overflow"


def sse(*frames) -> bytes:
    return "".join(
        f"data: {f if isinstance(f, str) else json.dumps(f)}\n\n" for f in frames
    ).encode()


async def test_openai_skips_non_object_chunks():
    body = sse("5", '"ping"', {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
               "[DONE]")
    p = OpenAIProvider(name="o", base_url="http://x/v1",
                       client=http(200, body.decode(), "text/event-stream"))
    events = await collect(p.stream(model="m", system="", messages=user(), tools=[]))
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["ok"]


@pytest.mark.parametrize("chunk", [
    {"choices": [{"delta": {"tool_calls": [{"index": "first", "function": {"name": "read"}}]}}]},
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": 5}}]}}]},
    {"choices": ["not a choice"]},
])
async def test_malformed_openai_chunks_are_provider_errors(chunk):
    body = sse(chunk, {"choices": [{"delta": {}, "finish_reason": "stop"}]})
    p = OpenAIProvider(name="o", base_url="http://x/v1",
                       client=http(200, body.decode(), "text/event-stream"))
    with pytest.raises(ProviderError) as info:
        await collect(p.stream(model="m", system="", messages=user(), tools=[]))
    assert info.value.code == "provider" and "malformed response" in str(info.value)


async def test_malformed_anthropic_events_are_provider_errors():
    body = sse({"type": "message_start", "message": {"usage": {"input_tokens": "many"}}},
               {"type": "message_stop"})
    p = AnthropicProvider(name="a", base_url="http://x/v1",
                          client=http(200, body.decode(), "text/event-stream"))
    with pytest.raises(ProviderError, match="malformed response"):
        await collect(p.stream(model="claude-opus-4-7", system="", messages=user(), tools=[]))


class _Stream(list):
    def close(self):
        pass


class _Runtime:
    def __init__(self, events=None, error=None):
        self.events, self.error = events or [], error

    def converse_stream(self, **_):
        if self.error:
            raise self.error
        return {"stream": _Stream(self.events)}

    invoke_model_with_response_stream = None


async def test_malformed_converse_events_are_provider_errors():
    events = [{"contentBlockDelta": {"contentBlockIndex": "x", "delta": {"text": "hi"}}}]
    p = BedrockProvider(name="bedrock", runtime=_Runtime(events), control=object())
    with pytest.raises(ProviderError, match="malformed response"):
        await collect(p.stream(model="amazon.nova-pro-v1:0", system="", messages=user(), tools=[]))


async def test_bedrock_input_too_long_is_a_context_overflow():
    from botocore.exceptions import ClientError

    error = ClientError({"Error": {"Code": "ValidationException",
                                   "Message": "Input is too long for requested model."},
                         "ResponseMetadata": {"HTTPStatusCode": 400}}, "ConverseStream")
    p = BedrockProvider(name="bedrock", runtime=_Runtime(error=error), control=object())
    with pytest.raises(ProviderError) as info:
        await collect(p.stream(model="amazon.nova-pro-v1:0", system="", messages=user(), tools=[]))
    assert info.value.code == "context_overflow"


async def test_an_unknown_aws_profile_is_an_auth_error(tmp_path, monkeypatch):
    # botocore raises ProfileNotFound while creating the clients, before any request
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    p = BedrockProvider(name="bedrock", profile="no-such-profile", region="us-east-1")
    with pytest.raises(ProviderError) as info:
        await collect(p.stream(model="us.anthropic.claude-opus-5-5", system="",
                               messages=user(), tools=[]))
    assert info.value.code == "auth" and "no-such-profile" in str(info.value)


def test_bedrock_hides_proxy_credentials():
    class ProxyConnectionError(Exception):
        pass

    p = BedrockProvider(name="bedrock", runtime=object(), control=object())
    err = p._error(ProxyConnectionError('Failed to connect to proxy URL: "http://bob:hunter2@proxy:8080"'))
    assert "hunter2" not in str(err) and "http://***@proxy:8080" in str(err)
    assert err.code == "connection"


# --- MCP servers that fail to start ----------------------------------------------------


def test_exception_groups_are_unwrapped():
    group = ExceptionGroup("unhandled errors in a TaskGroup", [OSError("pipe closed")])
    assert _describe(BaseExceptionGroup("outer", [group])) == "OSError: pipe closed"


async def test_a_server_that_exits_at_once_says_so():
    conn = Connection(ServerSpec(name="dead", command=sys.executable, args=["-c", "pass"]))
    with pytest.raises(ConnectionError):
        await conn.start()
    assert "Connection closed" in conn.error and "the server exited" in conn.error
    assert "ExceptionGroup" not in conn.error


async def test_a_server_that_never_answers_times_out_and_is_ended(tmp_path):
    pidfile = tmp_path / "pid"
    code = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(600)"
    conn = Connection(ServerSpec(name="hang", command=sys.executable, args=["-c", code],
                                 startup_timeout=2))
    start = time.monotonic()
    with pytest.raises(ConnectionError, match="no answer within 2 s"):
        await conn.start()
    assert time.monotonic() - start < 20
    pid = await read_pid(pidfile)
    assert await gone(pid, 10), "the hung server process was left running"
    assert not pid_alive(pid)
    await conn.close()


@pytest.mark.parametrize(("raw", "message"), [
    ({"command": "python", "args": "-c pass"}, "'args' must be list, not str"),
    ({"command": ["python"]}, "'command' must be str"),
    ({"command": "python", "env": ["A=1"]}, "'env' must be dict"),
    ({"url": "http://x", "mode": "Direct"}, "'mode' must be"),
    ({"command": "python", "timeout": "slow"}, "'timeout' must be int or float"),
])
async def test_wrongly_typed_server_settings_name_the_key(raw, message):
    conn = Connection(ServerSpec.from_config("bad", raw))
    with pytest.raises(ConnectionError):
        await conn.start()
    assert message in conn.error


async def test_a_broken_server_does_not_stop_the_session(make_runtime, workspace):
    rt = make_runtime(["fine"], servers=[
        ServerSpec(name="dead", command=sys.executable, args=["-c", "pass"]),
        ServerSpec(name="missing", command="no-such-command-xyz"),
    ])
    try:
        live = await rt.open(workspace=workspace)
        failed = {s["name"]: s["error"] for s in live.hub.summary() if s["error"]}
        assert set(failed) == {"dead", "missing"}
        done = [e for e in await collect(live.run("hello")) if e["type"] == "done"]
        assert done[-1]["stop_reason"] == "end_turn"
        assert "mcp.dead: unavailable" in live.hub.code_api_doc()
    finally:
        await rt.aclose()


async def test_closing_a_starting_server_does_not_wait(tmp_path):
    code = "import time; time.sleep(600)"
    conn = Connection(ServerSpec(name="hang", command=sys.executable, args=["-c", code]))
    start = asyncio.create_task(conn.start())
    await asyncio.sleep(1)
    began = time.monotonic()
    await conn.close()
    assert time.monotonic() - began < 8
    with pytest.raises(ConnectionError, match="closed while starting"):
        await start


# --- blank text, failed /compact, empty delegate task ------------------------------------


def test_no_adapter_sends_whitespace_only_text_blocks():
    from toolloom.llm.anthropic import to_anthropic_messages
    from toolloom.llm.bedrock import to_converse_messages

    messages = [Message(role="user", content="  \n"),
                Message(role="assistant", content="", tool_calls=[]),
                Message(role="tool", content=" ", tool_call_id="t1")]
    wire = json.dumps(to_anthropic_messages(messages))
    assert '"text": "  \n"' not in wire and '"content": " "' not in wire
    assert "(empty)" in wire and "(no output)" in wire
    converse = json.dumps(to_converse_messages(messages, model="amazon.nova-pro-v1:0"))
    assert '"text": "  \n"' not in converse and '"text": " "' not in converse


async def test_a_failed_compact_is_a_message(make_runtime, workspace, capsys):
    from toolloom.interfaces.cli import CLI

    rt = make_runtime()
    cli = CLI(rt, workspace=workspace, model=None, confirm=False)
    try:
        await cli.open()

        async def broken(focus=None):
            raise ProviderError("fake HTTP 500: down", status=500)

        cli.live.compact = broken
        assert await cli.command("/compact")
        assert "compaction failed: fake HTTP 500: down" in capsys.readouterr().out
    finally:
        await rt.aclose()


async def test_an_empty_delegate_task_is_refused(make_runtime, workspace):
    from mcp.shared.memory import create_connected_server_and_client_session

    from toolloom.interfaces.mcp_agent import create_agent_server

    rt = make_runtime()
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool("delegate", {"task": "   "})
        assert result.isError and "task is empty" in result.content[0].text
    assert rt.fake.requests == []


# --- the REPL's pre-filled prompt after a rewind ----------------------------------------

PNG_B64 = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQ"
           "AAAABJRU5ErkJggg==")


def repl(make_runtime, workspace, monkeypatch, inputs):
    """Run the REPL with a rewound message (and an image) pre-filled; `inputs` maps
    each prompt's prefill to what is typed (an exception is raised). Returns the turns
    run as (text, images) and the prefills each prompt got."""
    from toolloom.llm.types import Image

    rt = make_runtime()
    monkeypatch.setattr(cli_module, "Runtime", lambda config: rt)
    real_open = cli_module.CLI.open

    async def open_(self, *args, **kwargs):
        await real_open(self, *args, **kwargs)
        self.prefill, self.prefill_images = "again", [Image("image/png", PNG_B64)]

    turns, prefills = [], []

    async def turn(self, text, images=None):
        turns.append((text, images))
        return ""

    def read(prefill=None):
        prefills.append(prefill)
        answer = inputs.pop(0) if inputs else None
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(cli_module.CLI, "open", open_)
    monkeypatch.setattr(cli_module.CLI, "turn", turn)
    monkeypatch.setattr(cli_module, "_read_input", read)
    code = run_cli(rt.config, workspace=workspace, model=None, prompt=None, resume=None,
                   confirm=False)
    assert code == 0
    return turns, prefills


def test_ctrl_c_at_a_prefilled_prompt_drops_it_and_its_images(make_runtime, workspace,
                                                              monkeypatch):
    turns, prefills = repl(make_runtime, workspace, monkeypatch,
                           [KeyboardInterrupt(), "hello"])
    assert prefills == ["again", None, None]
    assert turns == [("hello", None)]


def test_a_rewound_message_is_resent_with_its_images(make_runtime, workspace, monkeypatch):
    turns, _ = repl(make_runtime, workspace, monkeypatch, ["again edited", "next"])
    (text, images), later = turns
    assert text == "again edited" and [i.data for i in images] == [PNG_B64]
    assert later == ("next", None)  # only the rewound message carries them


async def test_cli_rewind_keeps_the_messages_images(make_runtime, workspace, monkeypatch):
    from toolloom.interfaces.cli import CLI
    from toolloom.llm.types import Image

    rt = make_runtime(["seen"])
    cli = CLI(rt, workspace=workspace, model=None, confirm=False)
    try:
        await cli.open()
        await cli.turn("look", [Image("image/png", PNG_B64)])
        answers = iter(["c", "y"])  # conversation only, confirm
        cli.ask = lambda question: next(answers)
        await cli.restore("rewind", "1")
        assert cli.prefill == "look"
        assert [i.data for i in cli.prefill_images] == [PNG_B64]
    finally:
        await rt.aclose()


# -- review fixes: config numbers and bools, guard_stream scope, MCP startup timeout -------


@pytest.mark.parametrize("data, message", [
    ('{"port": Infinity}', "'port': expected a whole number"),
    ('{"port": NaN}', "'port': expected a whole number"),
    ({"port": 8000.5}, "'port': expected a whole number"),
    ('{"context": {"prune_at": Infinity}}', "'context.prune_at': expected a finite number"),
    ({"checkpoints": "false"}, "'checkpoints': expected true or false"),
    ({"checkpoints": 0}, "'checkpoints': expected true or false"),
])
def test_bad_numbers_and_bools_are_clear_errors(tmp_path, monkeypatch, data, message):
    write_config(tmp_path, monkeypatch, data)
    with pytest.raises(SystemExit) as info:
        load_config(tmp_path)
    assert message in str(info.value.code)


def test_whole_floats_and_real_bools_load(tmp_path, monkeypatch):
    write_config(tmp_path, monkeypatch, {"port": 8100.0, "checkpoints": False})
    cfg = load_config(tmp_path)
    assert cfg.port == 8100 and cfg.checkpoints is False


async def test_a_bug_in_our_request_building_is_not_a_provider_error(monkeypatch):
    import toolloom.llm.bedrock as bedrock_module
    import toolloom.llm.openai as openai_module

    def broken(*_args, **_kwargs):
        raise TypeError("our bug")

    monkeypatch.setattr(openai_module, "to_openai_messages", broken)
    p = OpenAIProvider(name="o", base_url="http://x/v1", client=http(200, "", "text/event-stream"))
    with pytest.raises(TypeError, match="our bug"):
        await collect(p.stream(model="m", system="", messages=user(), tools=[]))
    monkeypatch.setattr(bedrock_module, "to_converse_messages", broken)
    b = BedrockProvider(name="bedrock", runtime=_Runtime([]), control=object())
    with pytest.raises(TypeError, match="our bug"):
        await collect(b.stream(model="amazon.nova-pro-v1:0", system="", messages=user(), tools=[]))


async def test_malformed_response_errors_are_redacted():
    body = sse({"choices": [{"delta": {"tool_calls": [{"index": "sk-secret-key"}]}}]})
    p = OpenAIProvider(name="o", base_url="http://x/v1", api_key="sk-secret-key",
                       client=http(200, body.decode(), "text/event-stream"))
    with pytest.raises(ProviderError, match="malformed response") as info:
        await collect(p.stream(model="m", system="", messages=user(), tools=[]))
    assert "sk-secret-key" not in str(info.value) and "***" in str(info.value)


@pytest.mark.parametrize("startup_timeout", [30, 0])
async def test_a_servers_own_timeout_is_not_called_the_startup_timeout(monkeypatch,
                                                                         startup_timeout):
    async def own_timeout(self, stack):
        raise TimeoutError("the server's own timeout")

    monkeypatch.setattr(Connection, "_open", own_timeout)
    conn = Connection(ServerSpec.from_config("s", {"command": "x",
                                                   "startup_timeout": startup_timeout}))
    with pytest.raises(ConnectionError, match="the server's own timeout"):
        await conn.start()
    assert "no answer within" not in conn.error


async def test_a_bad_startup_timeout_names_the_key():
    conn = Connection(ServerSpec.from_config("s", {"command": "x", "startup_timeout": "soon"}))
    with pytest.raises(ConnectionError, match="'startup_timeout' must be int or float"):
        await conn.start()

"""Amazon Bedrock adapter, backend selection and attribution. Offline: boto3 clients
are replaced by fakes that record requests and replay recorded event streams."""

from __future__ import annotations

import json

import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from toolloom.config import Config, load_config, use_backend_default
from toolloom.interfaces.cli import CLI
from toolloom.llm.bedrock import BedrockProvider, bedrock_caps, to_converse_messages
from toolloom.llm.fake import FakeProvider
from toolloom.llm.gateway import Gateway, build_provider
from toolloom.llm.types import Completion, Image, Message, ToolCall, ToolSpec

ADD = ToolSpec("add", "Add two integers.", {"type": "object", "properties": {}})


class Stream(list):
    closed = False

    def close(self):
        self.closed = True


class FakeRuntime:
    def __init__(self, events=None, error=None):
        self.events, self.error, self.calls = events or [], error, []
        self.stream = None

    def _respond(self):
        if self.error:
            raise self.error
        self.stream = Stream(self.events)
        return self.stream

    def invoke_model_with_response_stream(self, **kwargs):
        self.calls.append(("invoke", kwargs))
        return {"body": self._respond()}

    def converse_stream(self, **kwargs):
        self.calls.append(("converse", kwargs))
        return {"stream": self._respond()}


class FakeControl:
    def list_foundation_models(self, **_):
        return {"modelSummaries": [
            {"modelId": "amazon.nova-pro-v1:0", "modelName": "Nova Pro", "outputModalities": ["TEXT"],
             "responseStreamingSupported": True, "inferenceTypesSupported": ["ON_DEMAND"]},
            {"modelId": "anthropic.claude-opus-5-5", "modelName": "Claude Opus 5.5",
             "outputModalities": ["TEXT"], "responseStreamingSupported": True,
             "inferenceTypesSupported": ["INFERENCE_PROFILE"]},
            {"modelId": "cohere.embed", "outputModalities": ["EMBEDDING"],
             "responseStreamingSupported": False, "inferenceTypesSupported": ["ON_DEMAND"]},
        ]}

    def list_inference_profiles(self, **kwargs):
        if kwargs.get("nextToken"):
            return {"inferenceProfileSummaries": [
                {"inferenceProfileId": "us.cohere.embed", "status": "ACTIVE",
                 "models": [{"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/cohere.embed"}]},
            ]}
        return {"nextToken": "page2", "inferenceProfileSummaries": [
            {"inferenceProfileId": "us.anthropic.claude-opus-5-5", "status": "ACTIVE",
             "inferenceProfileName": "US Claude Opus 5.5",
             "models": [{"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-opus-5-5"}]},
        ]}


def chunk(frame):
    return {"chunk": {"bytes": json.dumps(frame).encode()}}


def provider(runtime=None):
    return BedrockProvider(name="bedrock", runtime=runtime or FakeRuntime(), control=FakeControl())


async def drain(stream):
    return [event async for event in stream]


async def test_claude_goes_through_invoke_with_the_anthropic_body():
    runtime = FakeRuntime([
        chunk({"type": "message_start", "message": {"usage": {"input_tokens": 12, "output_tokens": 1}}}),
        chunk({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
        chunk({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}}),
        chunk({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
        chunk({"type": "content_block_start", "index": 1,
               "content_block": {"type": "tool_use", "id": "t1", "name": "add"}}),
        chunk({"type": "content_block_delta", "index": 1,
               "delta": {"type": "input_json_delta", "partial_json": '{"a": 2, "b": 3}'}}),
        chunk({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}}),
        chunk({"type": "message_stop"}),
    ])
    events = await drain(provider(runtime).stream(
        model="us.anthropic.claude-opus-5-5", system="sys",
        messages=[Message(role="user", content="add")], tools=[ADD], effort="high",
    ))
    kind, request = runtime.calls[0]
    body = json.loads(request["body"])
    assert kind == "invoke" and request["modelId"] == "us.anthropic.claude-opus-5-5"
    assert body["anthropic_version"] == "bedrock-2023-05-31"
    assert "model" not in body and "stream" not in body
    assert body["output_config"] == {"effort": "high"} and body["thinking"]["type"] == "adaptive"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    done = events[-1]
    assert isinstance(done, Completion) and done.stop_reason == "tool_use"
    assert done.message.tool_calls == [ToolCall(id="t1", name="add", arguments={"a": 2, "b": 3})]
    assert done.message.reasoning == "hm" and done.message.reasoning_signature == "sig"
    assert (done.usage.input_tokens, done.usage.output_tokens) == (12, 9)
    assert runtime.stream.closed


async def test_other_models_go_through_converse():
    runtime = FakeRuntime([
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "think"}}}},
        {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": "Sure. "}}},
        {"contentBlockStart": {"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "c1", "name": "add"}}}},
        {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": '{"a": 1,'}}}},
        {"contentBlockDelta": {"contentBlockIndex": 2, "delta": {"toolUse": {"input": ' "b": 2}'}}}},
        {"messageStop": {"stopReason": "tool_use"}},
        {"metadata": {"usage": {"inputTokens": 30, "outputTokens": 7, "cacheReadInputTokens": 4}}},
    ])
    events = await drain(provider(runtime).stream(
        model="openai.gpt-oss-20b-1:0", system="sys",
        messages=[Message(role="user", content="add 1 and 2")], tools=[ADD], effort="low",
        max_tokens=500,
    ))
    kind, request = runtime.calls[0]
    assert kind == "converse" and request["modelId"] == "openai.gpt-oss-20b-1:0"
    assert request["system"] == [{"text": "sys"}] and request["inferenceConfig"] == {"maxTokens": 500}
    assert request["toolConfig"]["tools"][0]["toolSpec"]["name"] == "add"
    assert request["additionalModelRequestFields"] == {"reasoning_effort": "low"}
    assert [e.type for e in events].count("reasoning_delta") == 1
    done = events[-1].message
    assert done.content == "Sure. " and done.reasoning == "think"
    assert done.tool_calls == [ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})]
    assert events[-1].usage.context_tokens == 34
    # the same model gets its own blocks back, reasoning included
    replay = to_converse_messages([Message(role="user", content="q"), done],
                                  model="openai.gpt-oss-20b-1:0")
    assert replay[1]["content"][0] == {"reasoningContent": {"reasoningText": {"text": "think"}}}


def test_converse_messages_alternate_and_flatten_tools_without_a_tool_config():
    png = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 16)
    history = [
        Message(role="user", content="look", images=[png]),
        Message(role="assistant", content="", tool_calls=[ToolCall("t1", "read", {"path": "a"})]),
        Message(role="tool", tool_call_id="t1", name="read", content="text", is_error=True),
        Message(role="user", content="and?"),
    ]
    out = to_converse_messages(history, model="amazon.nova-pro-v1:0")
    assert [m["role"] for m in out] == ["user", "assistant", "user"]  # tool result + user merged
    assert out[0]["content"][1]["image"]["format"] == "png"
    assert out[2]["content"][0]["toolResult"]["status"] == "error"
    flat = to_converse_messages(history, model="amazon.nova-pro-v1:0", with_tools=False)
    assert "toolUse" not in json.dumps(flat, default=str) and "[called read" in json.dumps(flat, default=str)


async def test_bedrock_errors_are_classified():
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "explicit deny"},
                          "ResponseMetadata": {"HTTPStatusCode": 403}}, "InvokeModelWithResponseStream")
    with pytest.raises(Exception) as info:
        await drain(provider(FakeRuntime(error=denied)).stream(
            model="us.anthropic.claude-opus-5-5", system="", messages=[Message(role="user", content="x")],
            tools=[]))
    assert info.value.code == "auth" and "model access" in str(info.value)
    throttled = ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "ConverseStream")
    with pytest.raises(Exception) as info:
        await drain(provider(FakeRuntime(error=throttled)).stream(
            model="amazon.nova-pro-v1:0", system="", messages=[Message(role="user", content="x")], tools=[]))
    assert info.value.code == "rate_limit" and info.value.retryable
    bad_id = ClientError({"Error": {"Code": "ValidationException",
                                    "Message": "The provided model identifier is invalid."}}, "ConverseStream")
    assert provider()._error(bad_id).code == "not_found"
    assert provider()._error(NoCredentialsError()).code == "auth"


async def test_bedrock_lists_profiles_and_on_demand_models():
    models = await provider().list_models()
    assert [m.id for m in models] == ["amazon.nova-pro-v1:0", "us.anthropic.claude-opus-5-5"]
    claude = models[1]
    assert claude.label == "US Claude Opus 5.5" and claude.context_window == 1_000_000
    assert bedrock_caps("us.anthropic.claude-opus-5-5").efforts[-1] == "max"
    assert bedrock_caps("amazon.nova-pro-v1:0").efforts == ()


def test_build_provider_and_config_for_bedrock(tmp_path, monkeypatch):
    p = build_provider("bedrock", {"type": "bedrock", "region": "eu-west-1", "profile": "saml"})
    assert isinstance(p, BedrockProvider) and (p.region, p.profile) == ("eu-west-1", "saml")
    monkeypatch.setenv("TOOLLOOM_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TOOLLOOM_PROVIDER", "bedrock")
    monkeypatch.setenv("TOOLLOOM_BEDROCK_REGION", "us-west-2")
    monkeypatch.delenv("TOOLLOOM_MODEL", raising=False)
    cfg = load_config(tmp_path)
    assert cfg.default_provider == "bedrock" and cfg.providers["bedrock"]["region"] == "us-west-2"
    assert cfg.model == "us.anthropic.claude-opus-5-5"  # that backend's own default
    cfg = Config(home=tmp_path, model="x", default_provider="commandcode")
    use_backend_default(cfg)  # commandcode has no default_model: unchanged
    assert cfg.model == "x"


async def test_gateway_stamps_the_backend_and_qualifies_refs():
    a, b = FakeProvider(["from a"]), FakeProvider(["from b"])
    gw = Gateway({"cc": a, "bedrock": b}, default_provider="cc", default_model="m")
    assert gw.backend("m") == "cc" and gw.backend("bedrock:us.x-v1:0") == "bedrock"
    assert gw.qualify("m") == "cc:m" and gw.qualify("bedrock:x") == "bedrock:x"
    assert [x["name"] for x in gw.backends() if x["default"]] == ["cc"]
    events = await drain(gw.stream(model="bedrock:x", system="", messages=[Message(role="user", content="hi")],
                                   tools=[]))
    assert events[-1].message.provider == "bedrock"
    assert "provider" in events[-1].message.to_dict()


async def test_session_remembers_its_backend_and_cli_switches_it(make_runtime, workspace, capsys):
    rt = make_runtime(["done"])
    bedrock = FakeProvider([])

    async def no_models():
        return []

    bedrock.list_models = no_models  # doesn't list "fake": the backend's default is used
    rt.gateway.providers["bedrock"] = bedrock
    rt.config.providers["bedrock"] = {"type": "bedrock", "default_model": "us.anthropic.claude-opus-5-5"}
    cli = CLI(rt, workspace=workspace, model=None, confirm=False)
    await cli.open()
    await cli.turn("hello")
    assert "via fake" in capsys.readouterr().err
    assert cli.live.session.meta["model"] == "fake:fake"  # qualified: survives a default change
    assert cli.live.info()["backend"] == "fake"
    await cli.command("/backend")
    listing = capsys.readouterr().out
    assert "bedrock" in listing and "in use" in listing
    await cli.command("/backend bedrock")
    assert cli.live.agent.model == "bedrock:us.anthropic.claude-opus-5-5"
    assert cli.live.info()["backend"] == "bedrock"
    await cli.command("/backend nope")
    assert "no backend 'nope'" in capsys.readouterr().out
    await rt.close_session(cli.live.id)

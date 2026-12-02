"""Images end to end (types, adapters, tools, agent, web, CLI) and the kernel's skill helpers."""

from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp import Image as McpImage

from toolloom.core.context import ContextConfig, estimate
from toolloom.interfaces.web.server import create_app
from toolloom.llm.anthropic import to_anthropic_messages
from toolloom.llm.fake import call
from toolloom.llm.openai import to_openai_messages
from toolloom.llm.types import MAX_IMAGE_BYTES, Image, Message, ToolCall
from toolloom.tools.hub import ServerSpec
from toolloom.tools.kernel import Kernel

from .conftest import collect

# A valid 1x1 PNG.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
PNG_B64 = base64.b64encode(PNG).decode()


# -- types ---------------------------------------------------------------------------------


def test_image_type_detection_limits_and_round_trip(tmp_path):
    assert Image.from_bytes(PNG).media_type == "image/png"
    assert Image.from_bytes(b"\xff\xd8\xff\xe0rest").media_type == "image/jpeg"
    with pytest.raises(ValueError, match="not a PNG"):
        Image.from_bytes(b"plain text")
    with pytest.raises(ValueError, match="Downscale"):
        Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * MAX_IMAGE_BYTES)
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(ValueError):
        Image.from_file(tmp_path / "a.txt")
    (tmp_path / "a.png").write_bytes(PNG)
    image = Image.from_file(tmp_path / "a.png")
    assert image.size == len(PNG)
    message = Message(role="user", content="look", images=[image])
    assert Message.from_dict(message.to_dict()) == message
    assert estimate(message) > estimate(Message(role="user", content="look")) + 1000


# -- provider adapters ---------------------------------------------------------------------


def _conversation():
    image = Image("image/png", PNG_B64)
    return [
        Message(role="user", content="what is this?", images=[image]),
        Message(role="assistant", tool_calls=[ToolCall("t1", "read", {"path": "a.png"}),
                                              ToolCall("t2", "read", {"path": "b.txt"})]),
        Message(role="tool", tool_call_id="t1", name="read", content="a.png", images=[image]),
        Message(role="tool", tool_call_id="t2", name="read", content="text"),
        Message(role="assistant", content="a red dot"),
    ]


def test_openai_images_in_user_content_and_after_tool_results():
    out = to_openai_messages("sys", _conversation())
    roles = [m["role"] for m in out]
    # the tool results stay together; their images follow in one user message
    assert roles == ["system", "user", "assistant", "tool", "tool", "user", "assistant"]
    assert out[1]["content"][0] == {"type": "text", "text": "what is this?"}
    assert out[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert out[3]["content"] == "a.png"
    assert [p["type"] for p in out[5]["content"]] == ["text", "image_url"]


def test_anthropic_images_in_user_blocks_and_tool_results():
    out = to_anthropic_messages(_conversation())
    first = out[0]["content"]
    assert [b["type"] for b in first] == ["text", "image"]
    assert first[1]["source"] == {"type": "base64", "media_type": "image/png", "data": PNG_B64}
    results = out[2]["content"]
    assert [b["type"] for b in results[0]["content"]] == ["text", "image"]
    assert results[1]["content"] == "text"  # tool results without images stay plain strings


# -- tools -----------------------------------------------------------------------------------


async def test_new_toolbox_directory_is_importable_in_a_running_kernel(make_runtime, workspace):
    rt = make_runtime(servers=[])
    live = await rt.open(workspace=workspace)
    try:
        name = "toolloom_example_jira"
        result, failed = await live.kernel.execute(
            f"import importlib.util\nimportlib.util.find_spec('{name}') is None"
        )
        assert not failed and result.strip() == "True"
        written = await live.hub.call("write", {
            "path": f".toolloom/tools/{name}.py", "content": "def keys():\n    return ['DOC-1']\n",
        })
        assert not written.is_error
        assert f"import {name}" in live.system_prompt()
        result, failed = await live.kernel.execute(f"import {name}\n{name}.keys()")
        assert not failed and result.strip() == "['DOC-1']", result
    finally:
        await rt.aclose()


async def test_save_skill_rejects_an_unknown_scope(make_runtime, workspace, tmp_path):
    from toolloom.core.skills import target_dir

    rt = make_runtime(servers=[])
    live = await rt.open(workspace=workspace)
    try:
        out, failed = await live.kernel.execute("save_skill('odd', 'Odd', 'x', scope='weird')")
        assert failed and "scope must be 'global' or 'project'" in out
        assert "odd" not in [s.name for s in live.skills()]  # nothing written anywhere
    finally:
        await rt.aclose()
    import pytest

    with pytest.raises(ValueError, match="scope"):
        target_dir("weird", workspace, tmp_path)
    assert target_dir("global", workspace, tmp_path) == tmp_path / "skills"


async def test_project_skill_uses_workspace_after_chdir(make_runtime, workspace):
    rt = make_runtime(servers=[])
    live = await rt.open(workspace=workspace)
    (workspace / "subdir").mkdir()
    try:
        out, failed = await live.kernel.execute(
            "import os\nos.chdir('subdir')\n"
            "save_skill('where', 'Show cwd', 'Run where.py', scope='project', "
            "files={'where.py': 'import os; print(os.getcwd())'})\n"
            "skill('where').run('where.py', quiet=True).out.strip() == ROOT"
        )
        assert not failed and out.rstrip().endswith("True"), out
        assert "where" in [s.name for s in live.skills()]
        out, failed = await live.kernel.execute("bg('echo ready', name='ready').wait_for('ready')")
        assert not failed and (workspace / ".toolloom" / "bg" / "ready.log").exists(), out
    finally:
        await rt.aclose()


async def test_read_tool_returns_an_image(make_runtime, workspace):
    (workspace / "dot.png").write_bytes(PNG)
    rt = make_runtime(servers=[])
    live = await rt.open(workspace=workspace)
    out = await live.hub.call("read", {"path": "dot.png"})
    assert not out.is_error and "image/png" in out.text
    assert out.images == [Image("image/png", PNG_B64)]
    await rt.aclose()


async def test_kernel_show_accepts_paths_bytes_and_mcp_results(workspace):
    (workspace / "dot.png").write_bytes(PNG)
    k = Kernel(workspace)
    try:
        out, err = await k.execute(
            "show('dot.png')\n"
            "show(open('dot.png', 'rb').read())\n"
            f"show({{'result': 'x', 'images': [{{'media_type': 'image/png', 'data': '{PNG_B64}'}}]}})"
        )
        assert not err, out
        assert "image 3 shown to the model" in out
        assert len(k.images) == 3 and k.images[0] == {"media_type": "image/png", "data": PNG_B64}
        out, err = await k.execute("1 + 1")  # images belong to one cell only
        assert k.images == []
        out, err = await k.execute("show(b'not an image')")
        assert err and "PNG, JPEG" in out
    finally:
        await k.close()


async def test_agent_sees_images_from_python_and_they_get_pruned(make_runtime, workspace):
    (workspace / "chart.png").write_bytes(PNG)
    seen = {}

    def answer(messages, tools):
        seen["images"] = [i for m in messages for i in m.images]
        return Message(role="assistant", content="a chart")

    rt = make_runtime([call("python", "c1", code="show('chart.png')"), answer], servers=[])
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("look at the chart"))
    result = next(e for e in events if e["type"] == "tool_result")
    assert result["images"] == [{"media_type": "image/png", "data": PNG_B64}]
    assert seen["images"] == [Image("image/png", PNG_B64)]  # the provider got the image
    tool = next(m for m in live.session.messages if m.role == "tool")
    assert tool.images and json.loads(live.session.path.read_text().splitlines()[2])

    # once it's old, pruning drops the image from what the model sees
    live.agent.context.config = ContextConfig(prune_at=0.0, protect_recent_tool_tokens=0)
    for i in range(2):
        rt.fake.queue(call("python", f"x{i}", code="print('more')"), "ok")
        await collect(live.run("again"))
    view = live.agent.context.view()
    assert not any(m.images for m in view if m.role == "tool")
    await rt.aclose()


async def test_user_images_reach_the_model(make_runtime, workspace):
    rt = make_runtime(["seen"], servers=[])
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("what's this?", [Image("image/png", PNG_B64)]))
    assert events[0]["images"][0]["media_type"] == "image/png"
    assert rt.fake.requests[0]["messages"][-1].images == [Image("image/png", PNG_B64)]
    await rt.aclose()


def screenshot_server() -> FastMCP:
    server = FastMCP("browser")

    @server.tool(structured_output=False)
    def screenshot() -> list:
        """Take a screenshot."""
        return ["page.png", McpImage(data=PNG, format="png")]

    return server


async def test_code_mode_images_can_be_shown(make_runtime, workspace):
    code = "shot = mcp.browser.screenshot()\nprint(shot['result'])\nshow(shot)"
    rt = make_runtime([call("python", "c1", code=code), "done"],
                      servers=[ServerSpec(name="browser", instance=screenshot_server())])
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("screenshot it"))
    result = next(e for e in events if e["type"] == "tool_result")
    assert not result["is_error"], result["content"]
    assert "page.png" in result["content"] and len(result["images"]) == 1
    await rt.aclose()


def test_web_send_attaches_images(make_runtime, workspace):
    (workspace / "shot.png").write_bytes(PNG)
    rt = make_runtime(["got it"], servers=[])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        r = client.post(f"/api/sessions/{sid}/messages",
                        json={"text": "see this", "images": ["../outside.png"]})
        assert r.status_code == 422
        r = client.post(f"/api/sessions/{sid}/messages",
                        json={"text": "see this", "images": ["shot.png"]})
        assert r.json() == {"started": True}
        lines = client.get(f"/api/sessions/{sid}/stream").text.splitlines()
        events = [json.loads(x[6:]) for x in lines if x.startswith("data: ")]
        assert events[0]["type"] == "user" and len(events[0]["images"]) == 1
        messages = client.get(f"/api/sessions/{sid}").json()["messages"]
        assert messages[0]["images"][0]["media_type"] == "image/png"


def test_cli_image_flag_needs_a_prompt(capsys):
    from toolloom.__main__ import main

    with pytest.raises(SystemExit):
        main(["-i", "shot.png"])
    assert "-p" in capsys.readouterr().err


# -- skills in the kernel --------------------------------------------------------------------


async def test_kernel_skill_helpers(make_runtime, workspace):
    folder = workspace / ".toolloom" / "skills" / "greet"
    (folder / "scripts").mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: greet\ndescription: Greets people.\n---\n\nRun scripts/hi.py NAME.\n"
    )
    (folder / "scripts" / "hi.py").write_text(
        "import os, sys\nprint('hi', sys.argv[1], os.path.basename(os.environ['SKILL_DIR']))\n"
    )
    (folder / "lib.py").write_text("COUNT = 0\ndef bump():\n    global COUNT\n    COUNT += 1\n    return COUNT\n")
    rt = make_runtime(servers=[])
    live = await rt.open(workspace=workspace)
    k = live.kernel
    out, err = await k.execute("[s.name for s in skills()]")
    assert not err and "'greet'" in out
    out, err = await k.execute("s = skill('greet'); print(s.instructions); s.files()")
    assert not err and out.startswith("Run scripts/hi.py NAME.")
    assert "'SKILL.md', 'lib.py', 'scripts/hi.py'" in out
    out, err = await k.execute("r = s.run('scripts/hi.py', 'Ada'); r.code")
    assert not err and out == "hi Ada greet\n0\n"
    out, err = await k.execute("lib = s.load('lib.py'); lib.bump(); lib.bump()")
    assert not err and out.strip() == "2"  # imported into the kernel: state is shared
    out, err = await k.execute("s.read('../../../../etc/hostname')")
    assert err and "outside the skill folder" in out
    out, err = await k.execute("skill('nope')")
    assert err and "Available: ['greet']" in out
    out, err = await k.execute(
        "new = save_skill('fresh', 'Brand new', 'Do it.', scope='project'); new.instructions"
    )
    assert not err and "'Do it.'" in out
    out, _ = await k.execute("sorted(s.name for s in skills())")
    assert "['fresh', 'greet']" in out
    await rt.aclose()


def test_image_from_file_is_typed_by_content_not_extension(tmp_path):
    # A fake .png must be refused up front: sent as image/png, the provider rejects it,
    # and the transcript would replay it on every later turn of the session.
    (tmp_path / "fake.png").write_text("not an image")
    with pytest.raises(ValueError, match="fake.png is named like an image but is not"):
        Image.from_file(tmp_path / "fake.png")
    (tmp_path / "real.jpg").write_bytes(PNG)  # misnamed: sent as what it is
    assert Image.from_file(tmp_path / "real.jpg").media_type == "image/png"
    (tmp_path / "shot").write_bytes(PNG)  # no extension
    assert Image.from_file(tmp_path / "shot").media_type == "image/png"


def test_mcp_image_results_are_typed_by_content():
    from mcp import types as mt

    from toolloom.tools.hub import _convert

    def result(data, mime):
        return mt.CallToolResult(content=[mt.ImageContent(type="image", data=data, mimeType=mime)])

    out = _convert(result(PNG_B64, "image/jpeg"))  # wrong type from the server
    assert [i.media_type for i in out.images] == ["image/png"]
    out = _convert(result(base64.b64encode(b"nope").decode(), "image/png"))
    assert out.images == [] and "omitted" in out.text
    out = _convert(result("!!not base64!!", "image/png"))
    assert out.images == [] and "omitted" in out.text


def test_web_send_refuses_a_fake_image_and_keeps_the_session_clean(make_runtime, workspace):
    (workspace / "fake.png").write_text("not an image")
    rt = make_runtime([])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        res = client.post(f"/api/sessions/{sid}/messages",
                          json={"text": "look", "images": ["fake.png"]})
        assert res.status_code == 422 and "not a PNG" in res.json()["detail"]
    assert rt.fake.requests == []

"""Web interface over the same runtime."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from mcp.shared.memory import create_connected_server_and_client_session

from toolloom.__main__ import main
from toolloom.config import load_config
from toolloom.interfaces.web.server import create_app
from toolloom.llm.fake import call
from toolloom.tools.hub import Connection

from .conftest import calc_server


def events_from(client, sid):
    with client.stream("GET", f"/api/sessions/{sid}/stream") as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    return [json.loads(line[6:]) for line in lines]


def test_web_session_run_and_history(make_runtime, workspace):
    rt = make_runtime([call("write", "c1", path="out.txt", content="hi"), "wrote it"])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        info = client.post("/api/sessions", json={"workspace": str(workspace)}).json()
        sid = info["id"]
        assert client.post(f"/api/sessions/{sid}/messages", json={"text": "write"}).json() == {
            "started": True}
        events = events_from(client, sid)
        assert events[-1] == {"type": "done", "stop_reason": "end_turn", "seq": len(events) - 1}
        assert (workspace / "out.txt").read_text() == "hi"

        detail = client.get(f"/api/sessions/{sid}").json()
        assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "tool", "assistant"]
        assert detail["servers"][0]["name"] == "workspace"
        assert client.get("/api/sessions").json()[0]["title"] == "write"

        # replay from an offset
        with client.stream("GET", f"/api/sessions/{sid}/stream?after={len(events) - 1}") as r:
            tail = [line for line in r.iter_lines() if line.startswith("data: ")]
        assert len(tail) == 1

        assert client.delete(f"/api/sessions/{sid}").json() == {"ok": True}
        assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_web_refuses_cross_origin_and_non_json(make_runtime, workspace):
    rt = make_runtime([])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        r = client.post("/api/sessions", json={}, headers={"Origin": "https://evil.example"})
        assert r.status_code == 403
        r = client.post("/api/sessions", content="{}", headers={"Content-Type": "text/plain"})
        assert r.status_code == 415
        r = client.get("/api/config", headers={"Host": "attacker.example"})
        assert r.status_code == 403
        assert client.get("/").status_code == 200
        assert client.get("/static/js/main.js").status_code == 200


def test_web_workspace_endpoints(make_runtime, workspace):
    import base64

    (workspace / "src").mkdir()
    (workspace / "src" / "app.py").write_bytes(b"print('hi')\n")
    rt = make_runtime([])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        entries = client.get(f"/api/sessions/{sid}/files").json()
        assert {"name": "src", "path": "src", "dir": True, "size": None} in entries
        assert client.get(f"/api/sessions/{sid}/file", params={"path": "src/app.py"}).json()["content"] == "print('hi')\n"
        assert client.get(f"/api/sessions/{sid}/file", params={"path": "../../etc/passwd"}).status_code == 403
        assert client.get(f"/api/sessions/{sid}/search", params={"q": "app"}).json()[0] == "src/app.py"
        up = client.post(f"/api/sessions/{sid}/upload",
                         json={"name": "notes.txt", "data": base64.b64encode(b"hello").decode()}).json()
        assert up["path"] == ".toolloom/uploads/notes.txt"
        assert (workspace / up["path"]).read_bytes() == b"hello"
        assert client.post(f"/api/sessions/{sid}/title", json={"title": "Renamed"}).json() == {"title": "Renamed"}
        assert client.get(f"/api/sessions/{sid}").json()["title"] == "Renamed"
        assert client.get(f"/api/sessions/{sid}/changes").json()["git"] is False
        dirs = client.get("/api/fs/dirs", params={"path": str(workspace)}).json()
        assert [d["name"] for d in dirs["dirs"]] == ["src"]


def test_web_mcp_server_management(make_runtime, workspace, tmp_path):
    import sys

    script = tmp_path / "srv.py"
    script.write_text(
        "from mcp.server.fastmcp import FastMCP\n"
        "s = FastMCP('echo')\n"
        "@s.tool()\n"
        "def shout(text: str) -> str:\n"
        "    '''Upper-case text.'''\n"
        "    return text.upper()\n"
        "s.run('stdio')\n"
    )
    rt = make_runtime([], servers=[])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        res = client.post("/api/mcp", json={"name": "echo", "config": {
            "command": sys.executable, "args": [str(script)]}}).json()
        assert res["connected"] and [t["name"] for t in res["tools"]] == ["shout"]
        # hot-attached to the already-open session, in Code Mode
        servers = client.get(f"/api/sessions/{sid}").json()["servers"]
        assert any(s["name"] == "echo" and s["mode"] == "code" for s in servers)
        assert "echo" in (rt.config.home / "config.json").read_text()
        assert client.post("/api/mcp", json={"name": "bad name", "config": {"command": "x"}}).status_code == 422
        assert client.delete("/api/mcp/echo").json() == {"ok": True}
        assert client.get("/api/mcp").json() == []
        servers = client.get(f"/api/sessions/{sid}").json()["servers"]
        assert not any(s["name"] == "echo" for s in servers)


async def test_global_server_edits_preserve_project_overrides(make_runtime, tmp_path, workspace, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("TOOLLOOM_HOME", str(home))
    monkeypatch.chdir(workspace)
    common = {"url": "https://example.invalid/mcp"}
    (home / "config.json").write_text(json.dumps({"mcpServers": {"calc": common}}))
    local = {**common, "headers": {"X-Project": "local"}}
    folder = workspace / ".toolloom"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"mcpServers": {
        "calc": local, "local-only": common, "workspace": common,
    }}))
    original_open = Connection._open

    async def open_memory(self, stack):
        if self.spec.url:
            return await stack.enter_async_context(
                create_connected_server_and_client_session(calc_server()._mcp_server)
            )
        return await original_open(self, stack)

    monkeypatch.setattr(Connection, "_open", open_memory)
    rt = make_runtime(config=load_config(workspace), servers=[])
    try:
        project = await rt.open(workspace=workspace)
        other = await rt.open(workspace=tmp_path / "other")
        local_conn = project.hub.connections["calc"]
        assert local_conn.spec.headers == local["headers"]
        assert local_conn is not other.hub.connections["calc"]
        assert "local-only" not in other.hub.connections
        assert {t.name for t in project.hub.tool_specs()} == {"edit", "python", "read", "write"}
        await rt.set_server("calc", {**common, "timeout": 10})
        assert project.hub.connections["calc"] is local_conn and local_conn.session is not None
        assert other.hub.connections["calc"].spec.timeout == 10
        saved = json.loads((home / "config.json").read_text())
        assert saved["mcpServers"] == {"calc": {**common, "timeout": 10}}
        await rt.remove_server("calc")
        assert "calc" not in other.hub.connections
        assert project.hub.connections["calc"] is local_conn
    finally:
        await rt.aclose()


def test_web_launch_flags_reach_server_defaults(tmp_path, workspace, monkeypatch):
    monkeypatch.setenv("TOOLLOOM_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TOOLLOOM_EFFORT", "high")
    monkeypatch.setenv("TOOLLOOM_PROVIDER", "ollama")

    def serve(app, **kwargs):
        with TestClient(app, base_url="http://localhost") as client:
            config = client.get("/api/config").json()
            assert config["workspace"] == str(workspace)
            assert config["model"] == "ollama:test" and config["effort"] is None
            info = client.post("/api/sessions", json={}).json()
            assert info["workspace"] == str(workspace) and info["model"] == "ollama:test"
            assert client.get("/api/skills").json()["workspace"] == str(workspace)

    monkeypatch.setattr("uvicorn.run", serve)
    assert main(["web", "-C", str(workspace), "-m", "ollama:test", "-e", "default"]) == 0


def test_web_raw_files_cannot_script_the_ui_origin(make_runtime, workspace):
    (workspace / "logo.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg">'
                                        "<script>fetch('/api/sessions')</script></svg>")
    rt = make_runtime()
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        r = client.get(f"/api/sessions/{sid}/raw", params={"path": "logo.svg"})
        assert r.status_code == 200
        assert r.headers["content-security-policy"].startswith("sandbox")
        assert r.headers["x-content-type-options"] == "nosniff"


async def test_session_running_in_another_process_is_read_not_repaired(make_runtime, workspace,
                                                                       tmp_path):
    """A subagent server (started by Codex) runs a session; the web UI opens it mid tool
    call. The web must not write a fake "interrupted" result into it, and a reload after
    the run must show the whole transcript, not the copy it first read."""
    import asyncio

    from toolloom.config import Config

    server = make_runtime(
        [call("python", "c1", code="import time; time.sleep(1.5); print('slow done')"),
         "finished"],
        config=Config(home=tmp_path / "home"),
    )
    web = make_runtime([], config=Config(home=tmp_path / "home"))
    live = await server.open(workspace=workspace)
    task = asyncio.create_task(_drain(live.run("go")))
    while not any(m.role == "assistant" for m in live.session.messages):
        await asyncio.sleep(0.05)

    view = await web.open(live.id)
    assert [m.role for m in view.session.messages] == ["user", "assistant"]
    assert view.external and view.info()["running"]
    try:
        await _drain(view.run("hijack"))
        raise AssertionError("ran a session another process is running")
    except RuntimeError as exc:
        assert "another ToolLoom process" in str(exc)

    await task
    view = await web.open(live.id)  # the UI's reload
    assert not view.external
    assert [m.role for m in view.session.messages] == ["user", "assistant", "tool", "assistant"]
    assert view.session.messages[2].content == "slow done\n"
    rows = [json.loads(line)["message"] for line in live.session.path.read_text().splitlines()]
    assert [r["role"] for r in rows] == ["user", "assistant", "tool", "assistant"]

    # The server's warm copy catches up with a turn the web ran in the meantime.
    web.fake.replies.append("from the web")
    await _drain(view.run("more"))
    server.fake.replies.append("back in the server")
    await _drain(live.run("again"))
    assert [m.content for m in live.session.messages if m.role == "assistant"][-3:] == [
        "finished", "from the web", "back in the server"]
    await server.aclose()
    await web.aclose()


async def _drain(agen):
    return [event async for event in agen]


def test_web_refuses_to_drive_a_session_running_elsewhere(make_runtime, workspace):
    from toolloom.core.session import SessionStore

    rt = make_runtime(["hi"])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        client.post(f"/api/sessions/{sid}/messages", json={"text": "hello"})
        events_from(client, sid)
        other = SessionStore(rt.config.sessions_dir).claim(sid)  # "another process"
        try:
            info = client.get(f"/api/sessions/{sid}").json()
            assert info["running"] and info["external"]
            assert client.get("/api/sessions").json()[0]["running"]
            r = client.post(f"/api/sessions/{sid}/messages", json={"text": "steer?"})
            assert r.status_code == 409
        finally:
            other.release()
        info = client.get(f"/api/sessions/{sid}").json()
        assert not info["running"] and not info["external"]


def test_a_dropped_session_lock_is_released(tmp_path):
    import gc

    from toolloom.core.session import SessionStore

    a, b = SessionStore(tmp_path), SessionStore(tmp_path)
    sid = a.create(tmp_path).id
    a.claim(sid)  # result discarded
    gc.collect()
    assert not b.busy(sid)


def test_web_mcp_disable_toggle_keeps_config(make_runtime, workspace):
    """The Settings toggle posts the stored config plus/minus `disabled`: a disabled
    server is persisted but not started, and re-enabling keeps every other key."""
    rt = make_runtime([], servers=[])
    cfg = {"url": "https://example.invalid/mcp", "transport": "sse", "timeout": 12,
           "mode": "direct", "prefix": False}
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        res = client.post("/api/mcp", json={"name": "remote", "config": {**cfg, "disabled": True}}).json()
        assert res["disabled"] and not res["connected"] and res["error"] is None
        saved = json.loads((rt.config.home / "config.json").read_text())["mcpServers"]
        assert saved == {"remote": {**cfg, "disabled": True}}
        servers = client.get(f"/api/sessions/{sid}").json()["servers"]
        assert not any(s["name"] == "remote" for s in servers)

        listed = client.get("/api/mcp").json()[0]
        enabled = {k: v for k, v in listed["config"].items() if k != "disabled"}
        res = client.post("/api/mcp", json={"name": "remote", "config": enabled}).json()
        assert not res["disabled"] and res["error"]  # tried to connect (and failed: .invalid)
        saved = json.loads((rt.config.home / "config.json").read_text())["mcpServers"]
        assert saved == {"remote": cfg}


def test_web_models_refresh_refetches(make_runtime):
    rt = make_runtime([])
    calls = []
    original = rt.fake.list_models

    async def counting():
        calls.append(1)
        return await original()

    rt.fake.list_models = counting
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        first = client.get("/api/models").json()
        client.get("/api/models")
        assert len(calls) == 1  # cached for the process
        assert client.get("/api/models", params={"refresh": "true"}).json() == first
        assert len(calls) == 2
        assert set(first[0]) >= {"id", "provider", "label", "context_window"}


def test_web_model_warns_about_an_unlisted_model(make_runtime, workspace):
    rt = make_runtime([])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        res = client.post(f"/api/sessions/{sid}/model", json={"model": "nope:nope"}).json()
        assert "doesn't list the model 'nope:nope'" in res["warning"]
        assert client.post(f"/api/sessions/{sid}/model", json={"model": "fake"}).json()["warning"] is None


def test_web_mcp_rejects_an_invalid_mode_without_saving_it(make_runtime):
    rt = make_runtime([], servers=[])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        res = client.post("/api/mcp", json={"name": "x", "config": {"command": "x", "mode": "weird"}})
        assert res.status_code == 422 and "mode" in res.json()["detail"]
        assert client.get("/api/mcp").json() == []
    assert not (rt.config.home / "config.json").exists()


def test_file_tree_hides_tool_caches(workspace):
    from toolloom.interfaces.web.files import list_files

    for name in ("__pycache__", ".pytest_cache", ".ruff_cache", ".git", ".venv", "src"):
        (workspace / name).mkdir()
    assert [e["name"] for e in list_files(workspace)] == [".venv", "src"]

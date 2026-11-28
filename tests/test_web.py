"""Web interface over the same runtime."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from toolloom.interfaces.web.server import create_app
from toolloom.llm.fake import call


def events_from(client, sid):
    with client.stream("GET", f"/api/sessions/{sid}/stream") as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    return [json.loads(line[6:]) for line in lines]


def test_web_session_run_and_history(make_runtime, workspace):
    rt = make_runtime([call("write", "c1", path="out.txt", content="hi"), "wrote it"])
    with TestClient(create_app(runtime=rt)) as client:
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
    with TestClient(create_app(runtime=rt)) as client:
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
    (workspace / "src" / "app.py").write_text("print('hi')\n")
    rt = make_runtime([])
    with TestClient(create_app(runtime=rt)) as client:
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
    with TestClient(create_app(runtime=rt)) as client:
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

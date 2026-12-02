"""Bad input to the web API gets a clear 4xx, never a 500 or a hang."""

from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient

from toolloom.interfaces.web import files
from toolloom.interfaces.web.server import create_app


@pytest.fixture
def client(make_runtime):
    rt = make_runtime(["ok"])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as c:
        c.runtime = rt
        yield c


@pytest.fixture
def sid(client, workspace):
    return client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]


def test_malformed_and_non_object_bodies_are_refused(client):
    json_ct = {"Content-Type": "application/json"}
    r = client.post("/api/sessions", content=b"{bad", headers=json_ct)
    assert r.status_code == 400 and "invalid JSON" in r.json()["detail"]
    r = client.post("/api/sessions", content=b'{"a": "\xff"}', headers=json_ct)
    assert r.status_code == 400
    r = client.post("/api/sessions", json=[1, 2])
    assert r.status_code == 422 and "JSON object" in r.json()["detail"]
    # A "simple" content type that merely mentions JSON needs no CORS preflight.
    r = client.post("/api/sessions", content=b"{}",
                    headers={"Content-Type": "text/plain; x=application/json"})
    assert r.status_code == 415
    assert client.post("/api/sessions", content=b"{}",
                       headers={"Content-Type": "application/json; charset=utf-8"}).status_code == 200


@pytest.mark.parametrize(("path", "payload", "message"), [
    ("/api/sessions", {"workspace": 5}, "workspace must be a string"),
    ("/api/sessions", {"model": 5}, "model must be a string"),
    ("/api/sessions", {"workspace": "C:\\x\x00y"}, "NUL"),
    ("/api/prompt", {"base": 5}, "base must be a string"),
    ("/api/prompt", {"base": ["a"]}, "base must be a string"),
    ("/api/prompt/instructions", {"content": 5}, "content must be a string"),
    ("/api/prompt/instructions", {"scope": "project", "content": "x"}, "session is required"),
    ("/api/skills", {"name": 5, "description": "d"}, "name must be a string"),
    ("/api/mcp", {"name": 5, "config": {"command": "x"}}, "name must be a string"),
    ("/api/mcp", {"name": "a", "config": {"command": "x", "args": "abc"}}, "args must be a list"),
    ("/api/mcp", {"name": "a", "config": {"command": "x", "args": [1]}}, "list of strings"),
    ("/api/mcp", {"name": "a", "config": {"command": "x", "env": [1]}}, "env must be an object"),
    ("/api/mcp", {"name": "a", "config": {"command": "x", "timeout": "abc"}}, "timeout"),
    ("/api/mcp", {"name": "a", "config": {"command": 5}}, "command must be a string"),
])
def test_wrong_types_are_422(client, path, payload, message):
    r = client.post(path, json=payload)
    assert r.status_code == 422, r.text
    assert message in r.json()["detail"]


@pytest.mark.parametrize(("endpoint", "payload", "message"), [
    ("messages", {"text": 5}, "text must be a string"),
    ("messages", {"text": "hi", "images": "x"}, "images must be a list"),
    ("messages", {"text": "hi", "images": 5}, "images must be a list"),
    ("messages", {"text": "hi", "images": {"a": 1}}, "images must be a list"),
    ("messages", {"text": "hi", "images": [5]}, "list of workspace-relative paths"),
    ("title", {"title": ["a"]}, "title must be a string"),
    ("model", {"model": 5}, "model must be a string"),
    ("effort", {"effort": 3}, "effort must be one of"),
    ("rewind", {"turn": 5}, "turn must be a string"),
    ("undo", {"expect": {"a": 1}}, "expect must be a list"),
    ("compact", {"focus": 5}, "focus must be a string"),
    ("upload", {"name": {"a": 1}, "data": "eA=="}, "name must be a string"),
    ("upload", {"name": "a", "data": 5}, "data must be a string"),
])
def test_wrong_types_on_a_session_are_422(client, sid, endpoint, payload, message):
    r = client.post(f"/api/sessions/{sid}/{endpoint}", json=payload)
    assert r.status_code == 422, r.text
    assert message in r.json()["detail"]
    assert not client.runtime.live[sid].running  # nothing was started


def test_workspace_that_is_a_file_is_422(client, workspace):
    (workspace / "a.txt").write_text("x")
    r = client.post("/api/sessions", json={"workspace": str(workspace / "a.txt")})
    assert r.status_code == 422 and "not a folder" in r.json()["detail"]


@pytest.mark.parametrize("bad", ["..\\x", "..\\..\\x", "C:\\x", "a/b", "x y", ".hidden"])
def test_session_ids_never_reach_a_path(client, bad, tmp_path):
    from urllib.parse import quote

    sessions = client.runtime.config.sessions_dir
    sessions.mkdir(parents=True, exist_ok=True)
    planted = sessions.parent / "x.jsonl"  # where "..\\x" would point
    planted.write_text("")
    q = quote(bad, safe="")
    for method, path in [("GET", ""), ("DELETE", ""), ("POST", "/stop"),
                         ("GET", "/files"), ("POST", "/messages")]:
        r = client.request(method, f"/api/sessions/{q}{path}",
                           json={"text": "x"} if method == "POST" else None)
        assert r.status_code == 404, (method, path, r.text)
    assert planted.exists()


def test_file_endpoints_refuse_bad_paths_with_4xx(client, sid, workspace):
    (workspace / "a.txt").write_text("hello")
    for path in ["../x", "..\\..\\x", "C:\\Windows\\win.ini", "/etc/passwd",
                 "\\\\host\\share\\x", "//host/share/x", "a\x00b", "a" * 5000]:
        for ep in ("file", "raw", "files"):
            r = client.get(f"/api/sessions/{sid}/{ep}", params={"path": path})
            assert 400 <= r.status_code < 500, (ep, path, r.status_code, r.text)
    assert client.get(f"/api/sessions/{sid}/file", params={"path": "a.txt"}).json()[
        "content"] == "hello"
    # A folder that can't be read (bad name) is a 4xx, and the picker falls back home.
    assert client.get("/api/fs/dirs", params={"path": "C:\\\x00"}).status_code == 200


def test_binary_and_huge_files_preview_safely(client, sid, workspace):
    (workspace / "bin.dat").write_bytes(b"\x00\x01" * 100)
    (workspace / "big.txt").write_bytes(b"x" * (files.MAX_PREVIEW + 10))
    assert client.get(f"/api/sessions/{sid}/file", params={"path": "bin.dat"}).json()["binary"]
    big = client.get(f"/api/sessions/{sid}/file", params={"path": "big.txt"}).json()
    assert big["truncated"] and len(big["content"]) == files.MAX_PREVIEW


@pytest.mark.parametrize(("name", "saved"), [
    ("notes.txt", "notes.txt"),
    ("..\\..\\evil.txt", "evil.txt"),
    ("../../evil.txt", "evil.txt"),
    ("C:\\Windows\\x.txt", "x.txt"),
    ("..", "file"),
    (".", "file"),
    ("a\x00b", "a_b"),
    ("a:b.txt", "a_b.txt"),  # not an NTFS alternate data stream of "a"
    ("a*?.txt", "a__.txt"),
    ("CON", "_CON"),
    ("nul.txt", "_nul.txt"),
    ("x. ", "x"),
])
def test_upload_names_are_made_safe(client, sid, workspace, name, saved):
    r = client.post(f"/api/sessions/{sid}/upload",
                    json={"name": name, "data": base64.b64encode(b"x").decode()})
    assert r.status_code == 200, r.text
    assert r.json()["path"] == f".toolloom/uploads/{saved}"
    assert (workspace / ".toolloom" / "uploads" / saved).read_bytes() == b"x"


def test_upload_limits(client, sid):
    long = client.post(f"/api/sessions/{sid}/upload", json={"name": "a" * 300 + ".txt",
                                                            "data": "eA=="}).json()
    assert long["path"].endswith(".txt") and len(long["path"].rsplit("/", 1)[1]) <= 120
    assert client.post(f"/api/sessions/{sid}/upload",
                       json={"name": "x", "data": "!!!"}).status_code == 422
    huge = "A" * (70_000_000)  # refused before decoding it
    assert client.post(f"/api/sessions/{sid}/upload",
                       json={"name": "x", "data": huge}).status_code == 413


def test_unexpected_errors_are_json_not_a_traceback(make_runtime, workspace):
    rt = make_runtime([])
    app = create_app(runtime=rt)

    @app.get("/api/boom")
    async def boom():
        raise RuntimeError("kaboom")

    with TestClient(app, base_url="http://localhost", raise_server_exceptions=False) as c:
        r = c.get("/api/boom")
    assert r.status_code == 500
    assert r.json() == {"detail": "internal error: RuntimeError: kaboom"}


def test_skill_file_that_is_not_utf8_still_opens(client, workspace):
    folder = client.runtime.config.home / "skills" / "latin"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_bytes(b"---\nname: latin\ndescription: caf\xe9\n---\n")
    r = client.get("/api/skills/file", params={"path": str(folder / "SKILL.md")})
    assert r.status_code == 200 and "caf" in r.json()["content"]
    (client.runtime.config.home / "AGENTS.md").write_bytes(b"\xff\xfe odd")
    assert client.get("/api/prompt").status_code == 200


def test_two_sends_at_once_run_one_turn(make_runtime, workspace):
    """The second message while the first runs is steered in, never a second run."""
    import threading

    rt = make_runtime(["first", "second"])
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        results = []

        def send(text):
            results.append(client.post(f"/api/sessions/{sid}/messages",
                                       json={"text": text}).json())

        threads = [threading.Thread(target=send, args=(t,)) for t in ("a", "b")]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert all(r.get("started") or r.get("steered") for r in results), results
        with client.stream("GET", f"/api/sessions/{sid}/stream") as r:
            events = [json.loads(line[6:]) for line in r.iter_lines()
                      if line.startswith("data: ")]
        assert events[-1]["type"] == "done"
        info = client.get(f"/api/sessions/{sid}").json()
        assert [m["content"] for m in info["messages"] if m["role"] == "user"] == ["a", "b"] \
            or [m["content"] for m in info["messages"] if m["role"] == "user"] == ["b", "a"]


def test_safe_name_unit():
    assert files.safe_name("") == "file"
    assert files.safe_name("COM1.tar.gz") == "_COM1.tar.gz"
    assert files.safe_name("ok name (1).png") == "ok name (1).png"


def test_compact_provider_failure_is_502_not_500(client, sid, monkeypatch):
    from toolloom.core.runtime import AgentSession
    from toolloom.llm.types import ProviderError

    async def boom(self, focus=None):
        raise ProviderError("model unavailable", status=503)

    monkeypatch.setattr(AgentSession, "compact", boom)
    r = client.post(f"/api/sessions/{sid}/compact", json={})
    assert r.status_code == 502 and "model unavailable" in r.json()["detail"]

    async def empty(self, focus=None):
        raise RuntimeError("empty summary")

    monkeypatch.setattr(AgentSession, "compact", empty)
    r = client.post(f"/api/sessions/{sid}/compact", json={})
    assert r.status_code == 502 and "empty summary" in r.json()["detail"]


@pytest.mark.parametrize("error", [
    json.JSONDecodeError("Expecting value", "x", 0), FileExistsError("workspace is a file"),
])
def test_session_that_cannot_open_is_422_not_500(client, monkeypatch, error):
    async def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(client.runtime, "open", broken)
    r = client.get("/api/sessions/abc123")
    assert r.status_code == 422 and "cannot open session" in r.json()["detail"]


# --- regressions from the interfaces review -------------------------------------------

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def run_events(client, sid):
    with client.stream("GET", f"/api/sessions/{sid}/stream") as r:
        return [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]


@pytest.mark.parametrize("bad", ["..\\..\\x", "..\\x"])
@pytest.mark.parametrize("op", ["undo", "redo", "rewind", "compact"])
def test_bad_session_ids_on_restore_routes_are_404(client, bad, op, monkeypatch):
    from urllib.parse import quote

    from toolloom.core.session import SessionStore

    def never(self, sid):
        raise AssertionError(f"store.busy reached with {sid!r}")

    monkeypatch.setattr(SessionStore, "busy", never)
    r = client.post(f"/api/sessions/{quote(bad, safe='')}/{op}", json={"turn": "x"})
    assert r.status_code == 404, r.text


def test_oversized_bodies_are_refused_before_reading(client, monkeypatch):
    from toolloom.interfaces.web import server

    monkeypatch.setattr(server, "MAX_BODY", 100)
    json_ct = {"Content-Type": "application/json"}
    big = json.dumps({"text": "x" * 200}).encode()
    r = client.post("/api/sessions", content=big, headers=json_ct)
    assert r.status_code == 413
    # No Content-Length (chunked): the streamed read stops at the limit.
    r = client.post("/api/sessions", content=iter([big[:60], big[60:]]), headers=json_ct)
    assert r.status_code == 413
    r = client.post("/api/sessions", content=b"{}", headers={**json_ct, "Content-Length": "x"})
    assert r.status_code == 400
    assert client.post("/api/sessions", json={}).status_code == 200


def test_rewind_flags_must_be_booleans(client, sid):
    r = client.post(f"/api/sessions/{sid}/rewind", json={"turn": "x", "conversation": "false"})
    assert r.status_code == 422 and "conversation must be true or false" in r.json()["detail"]
    r = client.post(f"/api/sessions/{sid}/undo", json={"preview": 1})
    assert r.status_code == 422 and "preview" in r.json()["detail"]


def test_inline_images_are_checked_and_reach_the_model(client, sid):
    url = f"/api/sessions/{sid}/messages"
    for images, message in [
        ([{"media_type": "image/png", "data": "not base64!"}], "cannot attach image 1"),
        ([{"media_type": "image/png", "data": base64.b64encode(b"<svg/>").decode()}],
         "not a PNG"),
        ([5], "images must be"),
        ([{"media_type": "image/png"}], "images must be"),
    ]:
        r = client.post(url, json={"text": "look", "images": images})
        assert r.status_code == 422 and message in r.json()["detail"], (images, r.text)
    # The claimed type is ignored: the bytes decide.
    image = {"media_type": "image/svg+xml", "data": base64.b64encode(PNG).decode()}
    assert client.post(url, json={"text": "look", "images": [image]}).json() == {"started": True}
    run_events(client, sid)
    sent = client.runtime.fake.requests[-1]["messages"][-1]
    assert [i.media_type for i in sent.images] == ["image/png"]


def test_a_rewound_message_gives_back_its_images_for_resending(client, sid):
    image = {"media_type": "image/png", "data": base64.b64encode(PNG).decode()}
    client.post(f"/api/sessions/{sid}/messages", json={"text": "look", "images": [image]})
    run_events(client, sid)
    turn = client.get(f"/api/sessions/{sid}/turns").json()[0]["id"]
    res = client.post(f"/api/sessions/{sid}/rewind",
                      json={"turn": turn, "conversation": True, "files": False})
    assert res.status_code == 200, res.text
    res = res.json()
    assert res["text"] == "look" and res["images"][0]["data"] == image["data"]
    # What the UI sends back is accepted as is.
    r = client.post(f"/api/sessions/{sid}/messages",
                    json={"text": res["text"], "images": res["images"]})
    assert r.json() == {"started": True}
    run_events(client, sid)
    assert client.runtime.fake.requests[-1]["messages"][-1].images[0].data == image["data"]


def test_create_checks_the_workspace_off_the_event_loop(client, workspace, monkeypatch):
    import asyncio

    seen = []
    real = type(workspace).is_dir
    (workspace / "f.txt").write_text("x")

    def is_dir(self):
        if self.name == "f.txt":
            try:
                asyncio.get_running_loop()
                seen.append("event loop")
            except RuntimeError:
                seen.append("thread")
        return real(self)

    monkeypatch.setattr(type(workspace), "is_dir", is_dir)
    r = client.post("/api/sessions", json={"workspace": str(workspace / "f.txt")})
    assert r.status_code == 422 and seen == ["thread"]

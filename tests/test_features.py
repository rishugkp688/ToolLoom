"""Titles, skills (agent-created, installed, executed), bg jobs, prompt override, tools API."""

from __future__ import annotations

import base64
import io
import zipfile

from fastapi.testclient import TestClient

from toolloom.core.skills import install_archive, list_skills
from toolloom.core.titles import clean_title
from toolloom.interfaces.web.server import create_app
from toolloom.llm.fake import call
from toolloom.llm.types import Message
from toolloom.tools.kernel import Kernel

from .conftest import collect


def test_clean_title():
    assert clean_title('"Fix Failing Auth Tests."\nmore') == "Fix Failing Auth Tests"
    assert clean_title("Title: Refactor Parser") == "Refactor Parser"


async def test_ai_title_generated_on_first_turn(make_runtime, workspace):
    def reply(messages, tools):
        if not tools:  # the title request carries no tools
            return Message(role="assistant", content='"Add Retry Logic To Client"')
        return Message(role="assistant", content="done")

    rt = make_runtime([reply, reply], titles=True)
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("please add retries to the http client"))
    kinds = [e["type"] for e in events]
    assert kinds[-2:] == ["title", "done"]
    assert live.session.meta["title"] == "Add Retry Logic To Client"
    assert live.session.meta["title_source"] == "auto"
    rt.fake.queue(reply)
    events = await collect(live.run("again"))  # no second title call
    assert "title" not in [e["type"] for e in events]
    await rt.aclose()


async def test_agent_creates_skill_then_runs_its_script(make_runtime, workspace):
    code = (
        "save_skill('greeter', 'Greets people by name', 'Run scripts/greet.py NAME', "
        "files={'scripts/greet.py': 'import sys\\nprint(\"hello\", sys.argv[1])\\n'})"
    )
    rt = make_runtime([call("python", "c1", code=code), "saved"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("make a greeter skill"))
    skill_dir = rt.config.home / "skills" / "greeter"
    assert (skill_dir / "SKILL.md").read_text().startswith("---\nname: greeter\n")
    # the new skill shows up in the system prompt immediately
    assert "- greeter: Greets people by name" in live.system_prompt()
    run = f"sh('python {skill_dir}/scripts/greet.py Ada')"
    rt.fake.queue(call("python", "c2", code=run), "ok")
    events = await collect(live.run("greet Ada"))
    result = next(e for e in events if e["type"] == "tool_result")
    assert "hello Ada" in result["content"] and not result["is_error"]
    await rt.aclose()


async def test_bg_jobs(workspace):
    k = Kernel(workspace)
    try:
        out, err = await k.execute(
            "j = bg('echo server-ready; sleep 30', name='srv')\nj.wait_for('server-ready', 10)")
        assert out.strip() == "True" and not err
        out, _ = await k.execute("list(jobs()), j.alive")
        assert out.strip() == "(['srv'], True)"
        out, _ = await k.execute("j.stop(); j.alive")
        assert out.strip() == "False"
        assert (workspace / ".toolloom" / "bg" / "srv.log").read_text().startswith("server-ready")
    finally:
        await k.close()


def make_zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buf.getvalue()


def test_install_archive_and_zip_slip(tmp_path):
    root = tmp_path / "skills"
    data = make_zip({
        "pack/pdf/SKILL.md": "---\nname: pdf\ndescription: PDFs\n---\nbody",
        "pack/pdf/scripts/x.py": "print(1)",
        "pack/csv/SKILL.md": "---\nname: csv\ndescription: CSVs\n---\nbody",
    })
    assert sorted(install_archive(root, "pack.zip", data)) == ["csv", "pdf"]
    assert (root / "pdf" / "scripts" / "x.py").exists()
    try:
        install_archive(root, "evil.zip", make_zip({"../../evil/SKILL.md": "x"}))
    except ValueError as exc:
        assert "unsafe" in str(exc)
    else:
        raise AssertionError("zip slip not blocked")


def test_web_skills_prompt_and_tools(make_runtime, workspace):
    rt = make_runtime([])
    with TestClient(create_app(runtime=rt)) as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        # built-in tools are listed from the MCP server itself
        tools = client.get("/api/tools").json()
        assert [t["name"] for t in tools["builtin"]["tools"]] == ["read", "write", "edit", "python"]
        # create, list, edit, delete a skill
        r = client.post("/api/skills", json={"name": "deploy", "description": "Deploy the app",
                                             "instructions": "Run make deploy", "scope": "project",
                                             "session": sid})
        assert r.status_code == 200
        listed = client.get("/api/skills", params={"session": sid}).json()["skills"]
        assert listed[0]["name"] == "deploy" and listed[0]["scope"] == "project"
        path = listed[0]["path"]
        new = "---\nname: deploy\ndescription: Ship it\n---\nRun make ship\n"
        assert client.post("/api/skills/file", json={"path": path, "content": new, "session": sid}).json() == {"ok": True}
        assert "- deploy: Ship it" in client.get("/api/prompt", params={"session": sid}).json()["preview"]
        assert client.post("/api/skills", json={"name": "Bad Name", "description": "x"}).status_code == 422
        assert client.get("/api/skills/file", params={"path": "/etc/passwd"}).status_code == 403
        # install a SKILL.md upload (global)
        md = "---\nname: notes\ndescription: Take notes\n---\nWrite notes.\n"
        r = client.post("/api/skills/install", json={"filename": "SKILL.md",
                                                     "data": base64.b64encode(md.encode()).decode()})
        assert r.json()["installed"] == ["notes"]
        assert any(s["name"] == "notes" for s in list_skills(workspace, rt.config.home))
        assert client.delete("/api/skills", params={"path": path, "session": sid}).json() == {"ok": True}
        # system prompt override + reset
        r = client.post("/api/prompt", json={"base": "You are a pirate coder."})
        assert r.json() == {"custom": True}
        prompt = client.get("/api/prompt", params={"session": sid}).json()
        assert prompt["preview"].startswith("You are a pirate coder.")
        assert client.post("/api/prompt", json={"base": ""}).json() == {"custom": False}
        client.post("/api/prompt/instructions", json={"scope": "project", "session": sid, "content": "Use tabs."})
        assert (workspace / "AGENTS.md").read_text() == "Use tabs."
        assert "Use tabs." in client.get("/api/prompt", params={"session": sid}).json()["preview"]


def test_prompt_lists_installed_programs(monkeypatch, tmp_path):
    from toolloom.core import prompt

    monkeypatch.setattr(prompt.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(prompt.shutil, "which", lambda exe: "/usr/bin/git" if exe == "git" else None)
    text = prompt.build_system_prompt(
        workspace=tmp_path, home=tmp_path, tool_guidance=[], code_api="", skills=[], toolbox=[]
    )
    assert "- Installed: git · not installed: bash, uv, node" in text
    assert "playwright browsers" in text.split("not installed:")[1]

    # probed live: a program installed later appears on the next build
    monkeypatch.setattr(prompt.shutil, "which", lambda exe: f"/usr/bin/{exe}")
    assert "not installed" not in prompt.available_programs()


async def test_cli_one_shot_reports_failure(make_runtime, workspace, capsys):
    from toolloom.interfaces.cli import CLI
    from toolloom.llm.types import ProviderError

    rt = make_runtime([ProviderError("fake HTTP 401: bad key", status=401), "all good"])
    cli = CLI(rt, workspace=workspace, model=None, confirm=False)
    await cli.open()
    await cli.turn("hi")
    assert cli.failed  # run_cli turns this into exit code 1 for -p
    assert "401" in capsys.readouterr().out
    await cli.turn("again")
    assert not cli.failed


def test_git_branch_keeps_slashes(tmp_path):
    from toolloom.interfaces.web.files import git_branch

    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/feature/login\n")
    assert git_branch(tmp_path) == "feature/login"
    (tmp_path / ".git" / "HEAD").write_text("0123456789abcdef\n")
    assert git_branch(tmp_path) == "01234567"


def test_skill_install_rejects_option_urls_and_drops_symlinks(tmp_path):
    import pytest

    from toolloom.core.skills import _copy_skill_dirs, install_url

    with pytest.raises(ValueError, match="URL"):
        install_url(tmp_path / "skills", "--upload-pack=touch /tmp/pwned")
    secret = tmp_path / "secret.txt"
    secret.write_text("private key")
    src = tmp_path / "src" / "evil"
    src.mkdir(parents=True)
    (src / "SKILL.md").write_text("---\nname: evil\ndescription: x\n---\nhi\n")
    (src / "key.txt").symlink_to(secret)
    assert _copy_skill_dirs(tmp_path / "src", tmp_path / "skills", False) == ["evil"]
    assert (tmp_path / "skills" / "evil" / "SKILL.md").exists()
    assert not (tmp_path / "skills" / "evil" / "key.txt").exists()

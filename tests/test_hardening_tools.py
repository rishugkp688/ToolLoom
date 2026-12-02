"""Regression tests for failure modes of the built-in tools, the kernel and the skill store:
each one must end in a clear error and a working kernel, never a crash or a hang."""

from __future__ import annotations

import base64
import io
import json
import stat
import subprocess
import zipfile

import pytest

from toolloom.core import skills as store
from toolloom.tools import builtin
from toolloom.tools.builtin import create_server
from toolloom.tools.hub import ServerSpec, ToolHub
from toolloom.tools.kernel import Kernel

from .conftest import PY

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 32
MD = "---\nname: {0}\ndescription: does {0}\n---\nbody\n"


async def make_hub(workspace):
    hub = ToolHub()
    kernel = Kernel(workspace, call_tool=hub.call_code, tool_index=hub.code_index)
    await hub.add(ServerSpec(name="workspace", mode="direct", prefix=False, timeout=0,
                             instance=create_server(workspace, kernel)))
    return hub, kernel


def make_zip(entries: dict[str, str | bytes], method=zipfile.ZIP_STORED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buf.getvalue()


# -- read / write / edit -------------------------------------------------------------------


async def test_read_types_images_by_content_not_extension(workspace):
    hub, kernel = await make_hub(workspace)
    try:
        (workspace / "fake.png").write_text("not an image")
        out = await hub.call("read", {"path": "fake.png"})
        assert out.is_error and "fake.png: not a PNG, JPEG, GIF or WebP image" in out.text
        (workspace / "photo.png").write_bytes(JPEG)  # a JPEG saved with the wrong name
        out = await hub.call("read", {"path": "photo.png"})
        assert not out.is_error and "image/jpeg" in out.text
        assert out.images and out.images[0].media_type == "image/jpeg"
    finally:
        await hub.close()
        await kernel.close()


async def test_edit_and_write_refuse_clearly(workspace):
    hub, kernel = await make_hub(workspace)
    try:
        (workspace / "latin1.txt").write_bytes("café\n".encode("latin-1"))
        out = await hub.call("edit", {"path": "latin1.txt", "old_string": "caf",
                                      "new_string": "tea"})
        assert out.is_error and "not UTF-8 text" in out.text and "codec" not in out.text
        assert (workspace / "latin1.txt").read_bytes() == "café\n".encode("latin-1")
        (workspace / "sub").mkdir()
        for tool, args in (("write", {"path": "sub", "content": "x"}),
                           ("write", {"path": "", "content": "x"}),
                           ("edit", {"path": "sub", "old_string": "a", "new_string": "b"})):
            out = await hub.call(tool, args)
            assert out.is_error and "is a directory" in out.text, (tool, out.text)
    finally:
        await hub.close()
        await kernel.close()


async def test_read_streams_big_files(workspace, monkeypatch):
    monkeypatch.setattr(builtin, "BIG_FILE", 100)
    hub, kernel = await make_hub(workspace)
    try:
        (workspace / "log.txt").write_bytes(
            b"".join(b"line %d\r\n" % i for i in range(1, 51)) + b"x" * 5000)
        out = await hub.call("read", {"path": "log.txt", "offset": 49, "limit": 2})
        assert out.text == "49\tline 49\n50\tline 50\n[lines 49-50 of 51]"
        out = await hub.call("read", {"path": "log.txt", "offset": 51})
        assert out.text.startswith("51\t" + "x" * 2000 + "... [")
        out = await hub.call("read", {"path": "log.txt", "offset": 99})
        assert "has only 51 lines" in out.text
        (workspace / "blob.bin").write_bytes(b"\0" * 500)
        out = await hub.call("read", {"path": "blob.bin"})
        assert "binary file (500 bytes)" in out.text
    finally:
        await hub.close()
        await kernel.close()


# -- kernel --------------------------------------------------------------------------------


async def test_kernel_survives_cells_that_break_its_streams_or_builtins(workspace):
    k = Kernel(workspace)
    try:
        await k.execute("x = 41")
        for code in ("import sys; sys.stdout.close()", "import sys; sys.stdout = None",
                     "import sys; sys.stderr = None; sys.stdout = None; 1/0",
                     "__builtins__ = None"):
            out, failed = await k.execute(code)
            assert "kernel process died" not in out, (code, out)
            out, failed = await k.execute("print(x + 1)")
            assert (out, failed) == ("42\n", False), code
    finally:
        await k.close()


async def test_tracebacks_leave_out_kernel_internals(workspace):
    k = Kernel(workspace)
    try:
        out, failed = await k.execute("show(42)")
        assert failed and "TypeError: show() can't display a int" in out
        assert "_kernel_child" not in out and '"<cell 1>"' in out
        out, failed = await k.execute("def (")
        assert failed and "SyntaxError" in out and "ast.py" not in out
        out, failed = await k.execute("import time; time.sleep(30)", timeout=1.5)
        assert failed and "KeyboardInterrupt" in out and "_kernel_child" not in out
    finally:
        await k.close()


async def test_timeout_in_a_top_level_await_keeps_kernel_state(workspace):
    """On Windows the interrupt must wake the kernel's event loop, or the cell ignores it
    and the kernel (with all its state) is killed. An earlier asyncio.run() (common in
    libraries) unhooks the loop's own signal wakeup there."""
    k = Kernel(workspace)
    try:
        await k.execute("x = 1\nimport asyncio\nasyncio.run(asyncio.sleep(0))")
        out, failed = await k.execute("import asyncio\nawait asyncio.sleep(60)", timeout=1.5)
        assert failed and "kernel state and background jobs were kept" in out, out
        out, failed = await k.execute("import asyncio\nawait asyncio.sleep(0)\nx")
        assert (out, failed) == ("1\n", False)
    finally:
        await k.close()


async def test_kernel_death_and_protocol_errors_recover(workspace):
    async def call_tool(server, tool, args):
        return True, len(args["a"])

    index = {"calc": {"size": ["calc", "size", {}, ["a"]]}}
    k = Kernel(workspace, call_tool=call_tool, tool_index=lambda: index)
    try:
        await k.execute("x = 1")
        out, failed = await k.execute("mcp.calc.size('x' * 61_000_000)")
        assert failed and "ToolError" in out and "limit is 60 MB" in out
        assert await k.execute("x") == ("1\n", False)  # the kernel kept its state
        out, failed = await k.execute("import os; os._exit(3)")
        assert failed and "exit code 3" in out
        # Garbage on the protocol pipe: the host restarts the kernel instead of
        # misreading everything after it.
        out, failed = await k.execute(
            "import sys; p = sys.modules['__main__']._PROTO_OUT; p.write('junk\\n'); p.flush()")
        assert failed and "kernel protocol error" in out and "restarted" in out
        assert await k.execute("1 + 1") == ("2\n", False)
        await k.close()
        assert await k.execute("'after close'") == ("'after close'\n", False)
    finally:
        await k.close()
    with pytest.raises(RuntimeError, match="cannot start the Python kernel"):
        await Kernel(workspace, python=str(workspace / "no-python.exe")).start()


async def test_show_checks_image_content(workspace):
    k = Kernel(workspace)
    try:
        (workspace / "fake.png").write_text("hello")
        out, failed = await k.execute("show('fake.png')")
        assert failed and "fake.png is not one" in out and not k.images
        out, failed = await k.execute("show({'media_type': 'image/png', 'data': '!!bad'})")
        assert failed and "not valid base64" in out
        (workspace / "photo.png").write_bytes(JPEG)
        out, failed = await k.execute("show('photo.png')")
        assert not failed and [i["media_type"] for i in k.images] == ["image/jpeg"]
        png = base64.b64encode(PNG).decode()
        out, failed = await k.execute(f"show({{'media_type': 'image/png', 'data': {png!r}}})")
        assert not failed and k.images == [{"media_type": "image/png", "data": png}]
    finally:
        await k.close()


async def test_bg_job_names_cannot_move_the_log(workspace):
    k = Kernel(workspace)
    try:
        out, failed = await k.execute(
            "j = bg('echo hi', name='../../escape'); j2 = bg('echo hi', name='a/b')\n"
            "j.stop(); j2.stop(); print(j.log); print(j2.log)")
        assert not failed, out
        logs = (workspace / ".toolloom" / "bg").resolve()
        for line in out.splitlines():
            assert workspace.joinpath(line).resolve().parent == logs, line
        assert not (workspace.parent / "escape.log").exists()
    finally:
        await k.close()


async def test_sh_and_skill_run_decode_utf8_output(workspace, tmp_path):
    k = Kernel(workspace, env={"TOOLLOOM_HOME": str(tmp_path / "home"),
                               "TOOLLOOM_SKILL_DIRS": json.dumps([str(tmp_path / "home" / "skills")])})
    try:
        code = (f"r = sh({PY + ' -c ' + json.dumps('print(chr(233), chr(10003))')!r}, quiet=True)\n"
                "s = save_skill('uni', 'd', 'i', files={'u.py': 'print(chr(233), chr(10003))'})\n"
                "print(repr(r.out), repr(s.run('u.py', quiet=True).out))")
        out, failed = await k.execute(code)
        assert not failed, out
        assert out.splitlines()[-1] == "'é ✓\\n' 'é ✓\\n'"
    finally:
        await k.close()


async def test_save_skill_validates_before_writing(workspace, tmp_path):
    home = tmp_path / "home"
    skills_dir = home / "skills"
    (skills_dir / "bom").mkdir(parents=True)
    (skills_dir / "bom" / "SKILL.md").write_bytes(("\ufeff" + MD.format("bom")).encode())
    (skills_dir / "broken" / "SKILL.md").mkdir(parents=True)  # a folder, not a file
    k = Kernel(workspace, env={"TOOLLOOM_HOME": str(home),
                               "TOOLLOOM_SKILL_DIRS": json.dumps([str(skills_dir)])})
    try:
        out, failed = await k.execute("save_skill('half', 'd', 'i', files={'../../x': 'x'})")
        assert failed and "escapes the skill folder" in out
        assert not (skills_dir / "half").exists()
        out, failed = await k.execute(
            "s = save_skill('raw', 'd', None, files={'data.bin': b'\\x00\\xff'})\n"
            "[(x.name, x.description) for x in skills()]")
        assert not failed, out
        assert (skills_dir / "raw" / "data.bin").read_bytes() == b"\x00\xff"
        assert "('bom', 'does bom')" in out and "broken" not in out
    finally:
        await k.close()


# -- skill store ---------------------------------------------------------------------------


def test_skill_md_with_a_bom_installs_and_lists(tmp_path):
    root = tmp_path / "home" / "skills"
    assert store.install_archive(root, "SKILL.md", ("\ufeff" + MD.format("notes")).encode()) \
        == ["notes"]
    (root / "folder-not-file" / "SKILL.md").mkdir(parents=True)
    listed = store.list_skills(tmp_path / "ws", tmp_path / "home")
    assert [(s["name"], s["description"]) for s in listed] == [("notes", "does notes")]


def test_archive_install_is_all_or_nothing(tmp_path):
    root = tmp_path / "skills"
    store.install_archive(root, "SKILL.md", MD.format("taken").encode())
    with pytest.raises(ValueError, match="both named 'dupe'"):
        store.install_archive(root, "a.zip", make_zip(
            {"a/SKILL.md": MD.format("dupe"), "b/SKILL.md": MD.format("dupe")}), overwrite=True)
    with pytest.raises(FileExistsError, match="taken"):
        store.install_archive(root, "a.zip", make_zip(
            {"a/SKILL.md": MD.format("fresh"), "b/SKILL.md": MD.format("taken")}))
    assert sorted(p.name for p in root.iterdir()) == ["taken"]


def test_archive_limits_and_corrupt_members(tmp_path, monkeypatch):
    root = tmp_path / "skills"
    monkeypatch.setattr(store, "MAX_ARCHIVE_BYTES", 10_000)
    monkeypatch.setattr(store, "MAX_ARCHIVE_FILE_BYTES", 6_000)
    many = {"b/SKILL.md": MD.format("b"), **{f"b/z{i}": b"\0" * 5_000 for i in range(3)}}
    bomb = make_zip(many, zipfile.ZIP_DEFLATED)
    assert len(bomb) < 2_000  # small upload, 15 KB unpacked
    with pytest.raises(ValueError, match="unpacks to over 0 MB, the limit for a skill"):
        store.install_archive(root, "a.zip", bomb)
    big = make_zip({"b/SKILL.md": MD.format("b"), "b/one": b"\0" * 7_000}, zipfile.ZIP_DEFLATED)
    with pytest.raises(ValueError, match="the limit for one file"):
        store.install_archive(root, "a.zip", big)
    with pytest.raises(ValueError, match="SKILL.md unpacks to over"):
        store.install_archive(root, "SKILL.md", MD.format("x").encode() + b" " * 7_000)
    assert not root.exists() or not any(root.iterdir())
    # sizes are also counted while unpacking, whatever the archive declares
    with zipfile.ZipFile(io.BytesIO(big)) as archive:
        member = archive.getinfo("b/one")
        with pytest.raises(ValueError, match="b/one unpacks to over"):
            store._unpack(archive, member, tmp_path / "out" / "one", 0)
    monkeypatch.setattr(store, "MAX_ARCHIVE_FILES", 3)
    with pytest.raises(ValueError, match="entries"):
        store.install_archive(root, "a.zip", make_zip({f"f{i}": "x" for i in range(4)}))
    data = bytearray(make_zip({"c/SKILL.md": MD.format("c"), "c/data.txt": "A" * 100}))
    data[data.index(b"A" * 100) + 50] = ord("B")  # bad CRC
    with pytest.raises(ValueError, match="can't unpack c/data.txt"):
        store.install_archive(root, "a.zip", bytes(data))


def test_create_skill_with_a_bad_file_leaves_nothing(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        store.create_skill(tmp_path, "half", "d", "i", files={"../outside.txt": "x"})
    assert not (tmp_path / "half").exists()


def test_delete_skill_removes_read_only_files(tmp_path):
    ws, home = tmp_path / "ws", tmp_path / "home"
    folder = store.create_skill(home / "skills", "ro", "d", "i", files={"a.py": "x"})
    (folder / "a.py").chmod(stat.S_IREAD)
    store.delete_skill(folder / "SKILL.md", ws, home)
    assert not folder.exists()


def test_git_install_never_prompts_and_explains_a_missing_git(tmp_path, monkeypatch):
    seen = {}

    def fake_run(args, **kwargs):
        seen.update(kwargs)
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="git is not installed"):
        store.install_url(tmp_path, "https://example.com/repo.git")
    assert seen["env"]["GIT_TERMINAL_PROMPT"] == "0" and seen["stdin"] == subprocess.DEVNULL


# -- review fixes: touched files, show(), bg() logs, timeouts --------------------------------


async def test_python_copies_count_as_touched(workspace):
    """On Windows shutil.copy2/copytree copy with CopyFile2, which raises no open event."""
    import os

    k = Kernel(workspace)
    try:
        await k.execute("open('a.txt', 'w').write('x')")
        k.take_touched()
        out, failed = await k.execute(
            "import shutil, os\nos.mkdir('src')\nshutil.copy2('a.txt', 'b.txt')\n"
            "shutil.copy('a.txt', 'src/c.txt')\nshutil.copytree('src', 'dst')")
        assert not failed, out
        touched = {os.path.normcase(p) for p in k.take_touched()}
        for rel in ("b.txt", "src/c.txt", "dst/c.txt"):
            assert os.path.normcase(str(workspace.resolve() / rel)) in touched, (rel, touched)
    finally:
        await k.close()


async def test_show_accepts_line_wrapped_base64(workspace):
    wrapped = base64.encodebytes(PNG).decode()
    assert "\n" in wrapped.strip()
    k = Kernel(workspace)
    try:
        out, failed = await k.execute(
            f"show({{'media_type': 'image/png', 'data': {wrapped!r}}})")
        assert not failed, out
        assert [i["data"] for i in k.images] == [base64.b64encode(PNG).decode()]
        out, failed = await k.execute("show({'media_type': 'image/png', 'data': 5})")
        assert failed and "not valid base64" in out, out
    finally:
        await k.close()


async def test_bg_job_names_never_share_a_log(workspace):
    k = Kernel(workspace)
    try:
        out, failed = await k.execute(
            "jobs = [bg('echo hi', name=n) for n in ('a!', 'a?', 'Job', 'job', 'nul', 'srv')]\n"
            "for j in jobs: j.stop()\n"
            "import os\nprint(' '.join(os.path.basename(j.log) for j in jobs))")
        assert not failed, out
        names = out.split()
        assert len({n.lower() for n in names}) == 6, names
        assert names[3] == "job.log" and names[5] == "srv.log"  # plain names stay plain
        assert names[4] != "nul.log" and names[4].startswith("nul-")
    finally:
        await k.close()


async def test_a_timed_out_cell_keeps_the_images_it_showed(workspace):
    png = base64.b64encode(PNG).decode()
    k = Kernel(workspace)
    try:
        out, failed = await k.execute(
            f"import base64, time\nshow(base64.b64decode({png!r}))\ntime.sleep(60)", timeout=2)
        assert failed and "kernel state and background jobs were kept" in out, out
        assert k.images == [{"media_type": "image/png", "data": png}]
    finally:
        await k.close()

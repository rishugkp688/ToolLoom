"""Cross-platform behaviour: Windows and POSIX differ in locks, shells and newlines."""

from __future__ import annotations

import sys

from toolloom.core import prompt
from toolloom.core.session import SessionStore
from toolloom.tools.kernel import Kernel


def test_prompt_names_the_shell_and_quotes_for_it(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert "cmd.exe" in prompt.shell_line()
    assert prompt._quote(r"C:\Program Files\py.exe") == '"C:\\Program Files\\py.exe"'
    monkeypatch.setattr(sys, "platform", "linux")
    assert "/bin/sh" in prompt.shell_line()
    assert prompt._quote("/opt/my py/bin/python") == "'/opt/my py/bin/python'"


def test_a_claimed_session_is_busy_until_released(tmp_path):
    store = SessionStore(tmp_path)
    first = store.claim("s1")
    assert first is not None and store.busy("s1")
    assert store.claim("s1") is None  # a second claim (as another process would) fails
    first.release()
    assert not store.busy("s1")
    again = store.claim("s1")
    assert again is not None
    again.release()


async def test_cell_output_uses_plain_newlines(workspace):
    k = Kernel(workspace)
    try:
        out, failed = await k.execute("print('a'); print('b'); sh('echo c')")
        assert not failed and out.replace("c \n", "c\n") == "a\nb\nc\n<exit 0>\n"
    finally:
        await k.close()

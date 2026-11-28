"""AI-generated session titles (one tiny model call per session)."""

from __future__ import annotations

import asyncio
import re

from ..llm.gateway import Gateway
from ..llm.types import Completion, Message

PROMPT = """\
Write a short, specific title (3 to 7 words) for a coding-assistant conversation
that begins with the request below. Use title case. Reply with the title only:
no quotes, no trailing punctuation, no preamble."""


def clean_title(raw: str) -> str:
    text = raw.strip().splitlines()[0] if raw.strip() else ""
    text = re.sub(r"^(title\s*:\s*)", "", text, flags=re.I)
    text = text.strip(" \"'`*#.").strip()
    return text[:80]


async def generate_title(gateway: Gateway, model: str | None, request: str,
                         timeout: float = 25.0) -> str | None:
    async def call() -> str:
        text = ""
        async for event in gateway.stream(
            model=model, system=PROMPT, tools=[], max_tokens=800,
            messages=[Message(role="user", content=f"<request>\n{request[:3000]}\n</request>")],
        ):
            if isinstance(event, Completion):
                text = event.message.content
        return text

    try:
        title = clean_title(await asyncio.wait_for(call(), timeout))
    except Exception:  # noqa: BLE001 - a title is never worth failing a run
        return None
    return title or None

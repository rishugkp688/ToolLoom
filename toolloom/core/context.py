"""Context management.

Three layers, cheapest first:

1. **Spill** – a tool output larger than ``max_tool_output_chars`` is saved to
   ``.toolloom/outputs/`` and only its head and tail enter the transcript, with
   the file path so the model can page through it.
2. **Prune** – past ``prune_at`` of the window, old tool outputs outside the
   recent tail are replaced by a one-line stub. This is recorded in the session
   (sticky), so the prompt prefix stays stable and cacheable.
3. **Compact** – past ``compact_at``, everything before the recent tail is
   summarised by the model into a structured hand-off note that replaces it.

Token counts are estimated (chars/4) and continuously calibrated against the
usage numbers the provider reports.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..llm.gateway import Gateway
from ..llm.types import IMAGE_TOKENS, Completion, Message
from .session import Session

SUMMARY_PROMPT = """\
You are compacting the history of a coding-agent session so work can continue
in a fresh context window. Write a dense hand-off note for the agent itself.
Use exactly these sections (omit a section only if empty):

## Goal
What the user ultimately wants, including constraints and preferences they stated.
## Progress
What has been done, decisions made and why. Be concrete.
## Files
Paths read, created or modified, with one line on the role/state of each.
## Key facts
Commands, APIs, errors, values, and anything learned that must not be rediscovered.
## Open issues
Failures, unknowns, things the user still has to confirm.
## Next steps
The immediate next actions, in order.

Preserve exact identifiers (paths, function names, error strings). Do not invent
anything. Do not address the user."""


@dataclass
class ContextConfig:
    max_tool_output_chars: int = 30_000
    prune_at: float = 0.55
    compact_at: float = 0.80
    keep_recent_fraction: float = 0.25  # of the window, kept verbatim after compaction
    protect_recent_tool_tokens: int = 40_000
    reserve_output_tokens: int = 16_000


def estimate(message: Message) -> int:
    size = len(message.content) + len(message.reasoning or "")
    for call in message.tool_calls:
        size += len(call.name) + len(json.dumps(call.arguments, ensure_ascii=False))
    return size // 4 + 6 + IMAGE_TOKENS * len(message.images)


class ContextManager:
    def __init__(self, session: Session, gateway: Gateway, config: ContextConfig | None = None):
        self.session = session
        self.gateway = gateway
        self.config = config or ContextConfig()
        self.ratio = 1.0  # real tokens / estimated tokens

    # -- the view sent to the model -------------------------------------------------

    def view(self) -> list[Message]:
        s = self.session
        start = s.compaction.first_kept if s.compaction else 0
        out: list[Message] = []
        if s.compaction:
            out.append(
                Message(
                    role="user",
                    content=(
                        "<context-summary>\n"
                        + s.compaction.summary.strip()
                        + "\n</context-summary>\n"
                        "Earlier conversation was compacted into the summary above. "
                        "Continue from it; re-read files if you need their exact contents."
                    ),
                )
            )
        for i in range(start, len(s.messages)):
            m = s.messages[i]
            if i in s.pruned and m.role == "tool":
                m = Message(
                    role="tool",
                    tool_call_id=m.tool_call_id,
                    name=m.name,
                    is_error=m.is_error,
                    content=_stub(m.content),
                )
            out.append(m)
        return out

    def tokens(self, system: str, messages: list[Message]) -> int:
        raw = len(system) // 4 + sum(estimate(m) for m in messages)
        return int(raw * self.ratio)

    def calibrate(self, system: str, messages: list[Message], real_prompt_tokens: int) -> None:
        raw = len(system) // 4 + sum(estimate(m) for m in messages)
        if raw > 1000 and real_prompt_tokens > 0:
            self.ratio = max(0.5, min(3.0, real_prompt_tokens / raw))

    # -- layer 1: spill ----------------------------------------------------------------

    def spill(self, text: str, call_id: str) -> str:
        limit = self.config.max_tool_output_chars
        if len(text) <= limit:
            return text
        head, tail = text[: int(limit * 0.6)], text[-int(limit * 0.3) :]
        lines = text.count("\n") + 1
        folder = self.session.workspace / ".toolloom" / "outputs"
        path = folder / f"{self.session.id}-{len(self.session.messages)}-{_safe(call_id)}.txt"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        except OSError as exc:  # read-only, disk full, path too long: truncate inline
            return (
                f"{head}\n\n[... {len(text) - len(head) - len(tail)} characters omitted "
                f"({len(text)} chars, {lines} lines). The full output could not be saved "
                f"({type(exc).__name__}: {exc}).]\n\n{tail}"
            )
        try:
            shown = path.relative_to(self.session.workspace).as_posix()
        except ValueError:
            shown = str(path)
        return (
            f"{head}\n\n[... {len(text) - len(head) - len(tail)} characters omitted. The full "
            f"output ({len(text)} chars, {lines} lines) is saved at {shown} — page through it "
            f"with read(offset, limit) or search it with python ...]\n\n{tail}"
        )

    # -- layer 2: prune ------------------------------------------------------------------

    def maybe_prune(self, system: str, window: int) -> bool:
        view = self.view()
        if self.tokens(system, view) < window * self.config.prune_at:
            return False
        s = self.session
        start = s.compaction.first_kept if s.compaction else 0
        protected, candidates = 0, set()
        for i in range(len(s.messages) - 1, start - 1, -1):
            m = s.messages[i]
            if m.role != "tool" or i in s.pruned:
                continue
            cost = int(estimate(m) * self.ratio)
            if protected == 0 or protected + cost <= self.config.protect_recent_tool_tokens:
                protected += cost
            elif len(m.content) > 400 or m.images:
                candidates.add(i)
        if candidates:
            s.add_pruned(candidates)
        return bool(candidates)

    # -- layer 3: compact ------------------------------------------------------------------

    def needs_compaction(self, system: str, window: int) -> bool:
        budget = max(window - self.config.reserve_output_tokens, window // 2)
        return self.tokens(system, self.view()) >= budget * self.config.compact_at

    def _cut_point(self, window: int) -> int | None:
        s = self.session
        start = s.compaction.first_kept if s.compaction else 0
        keep = int(window * self.config.keep_recent_fraction)
        total, i = 0, len(s.messages)
        while i > start:
            total += int(estimate(s.messages[i - 1]) * self.ratio)
            if total > keep:
                break
            i -= 1
        # Prefer a user-turn boundary at or after i; else any assistant message.
        for kinds in (("user",), ("assistant",)):
            for j in range(max(i, start + 1), len(s.messages)):
                if s.messages[j].role in kinds:
                    return j
        # The newest messages alone are over the keep budget (a big paste or tool
        # result): keep from the latest user/assistant message and summarise the rest.
        for j in range(len(s.messages) - 1, start, -1):
            if s.messages[j].role in ("user", "assistant"):
                return j
        return None

    async def compact(
        self, model: str | None, window: int, *, focus: str | None = None
    ) -> str | None:
        """Summarise old history. Returns the summary, or None if there was nothing to do."""
        cut = self._cut_point(window)
        s = self.session
        start = s.compaction.first_kept if s.compaction else 0
        if cut is None or cut <= start:
            return None
        transcript = _render(s.messages[start:cut], s.pruned, start)
        budget_chars = max(20_000, int((window - 8_000) * 3))  # leave room for the reply
        if len(transcript) > budget_chars:
            half = budget_chars // 2
            transcript = transcript[:half] + "\n\n[... middle omitted ...]\n\n" + transcript[-half:]
        prompt = ""
        if s.compaction:
            prompt += f"<previous-summary>\n{s.compaction.summary}\n</previous-summary>\n\n"
        prompt += f"<transcript>\n{transcript}\n</transcript>"
        if focus:
            prompt += f"\n\nThe user asked the summary to focus on: {focus}"
        summary = ""
        async for event in self.gateway.stream(
            model=model,
            system=SUMMARY_PROMPT,
            tools=[],
            max_tokens=8000,
            messages=[Message(role="user", content=prompt)],
        ):
            if isinstance(event, Completion):
                summary = event.message.content.strip()
        if not summary:
            raise RuntimeError("compaction produced an empty summary")
        s.add_compaction(summary, cut)
        return summary


def _render(messages: list[Message], pruned: set[int], offset: int) -> str:
    parts = []
    for k, m in enumerate(messages):
        if m.role == "user":
            note = f"\n[{len(m.images)} image(s) attached]" if m.images else ""
            parts.append(f"[user]\n{m.content}{note}")
        elif m.role == "assistant":
            text = m.content
            for c in m.tool_calls:
                args = json.dumps(c.arguments, ensure_ascii=False)
                if len(args) > 1500:
                    args = args[:1500] + "…"
                text += f"\n<call {c.name}>{args}</call>"
            parts.append(f"[assistant]\n{text.strip()}")
        else:
            body = _stub(m.content) if (k + offset) in pruned else m.content
            if len(body) > 2500:
                body = body[:1500] + "\n…\n" + body[-800:]
            if m.images:
                body += f"\n[{len(m.images)} image(s) not included in this summary input]"
            parts.append(f"[tool result{' ERROR' if m.is_error else ''}: {m.name}]\n{body}")
    return "\n\n".join(parts)


def _stub(content: str) -> str:
    first = " ".join(content[:200].split())
    return f"[old tool output pruned to save context ({len(content)} chars). Began: {first}…]"


def _safe(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text)[:60]

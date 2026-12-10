"""``stress()``: run your own history code against the states an agent really gets into.

Your function takes the stored history and returns the messages you would send: trimming,
summarising, reloading from a database, resuming after a crash. ``stress()`` calls it on
three groups of histories built from one clean transcript, and checks every answer.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from ._match import match
from ._providers import Adapter, get_adapter, normalize
from ._types import Message, Provider
from .validate import validate

HistoryFunction = Callable[[list[Message]], Any]

TURN, CRASHED, QUEUED = "turn", "crashed", "queued"
GROUPS = {
    TURN: "a healthy conversation, at each point you would call the model",
    CRASHED: "the process stopped while a tool was running, then the user wrote again",
    QUEUED: "the user wrote while a tool was still running",
}

REJECTED = "rejected"  # the provider would refuse the request
LOST_UNREAD = "lost_unread"  # something the model has not read yet is gone
LOST_SYSTEM = "lost_system"  # no error from the API: the instructions are just gone
RAISED = "raised"

# The stable start of each provider error. Sources are in docs/rules.md.
_PAIRING = {
    "openai": "An assistant message with 'tool_calls' must be followed by tool messages",
    "anthropic": "`tool_use` ids were found without `tool_result` blocks immediately after",
}
API_ERRORS: dict[str, dict[str, str]] = {
    "openai": {
        "unanswered_tool_call": _PAIRING["openai"],
        "misplaced_tool_result": _PAIRING["openai"],
        "orphan_tool_result": "messages with role 'tool' must be a response to a preceeding "
        "message with 'tool_calls'",
        "duplicate_tool_result": "Duplicate value for 'tool_call_id'",
    },
    "anthropic": {
        "unanswered_tool_call": _PAIRING["anthropic"],
        "misplaced_tool_result": _PAIRING["anthropic"],
        "tool_result_not_first": _PAIRING["anthropic"],
        "orphan_tool_result": "unexpected `tool_use_id` found in `tool_result` blocks",
        "duplicate_tool_call_id": "`tool_use` ids must be unique",
        "empty_content": "text content blocks must be non-empty",
    },
}


@dataclass(frozen=True)
class Failure:
    group: str
    reason: str
    state: int
    """Number of the history within the run; one history can fail for two reasons."""
    detail: str
    input: list[Message]
    output: Any


@dataclass(frozen=True)
class StressReport:
    """The result of ``stress()``. Truthy when every history came back sendable."""

    provider: Provider
    tried: dict[str, int]
    changed: int
    """Healthy histories your function changed. 0 means nothing was trimmed."""
    failures: tuple[Failure, ...]

    @property
    def ok(self) -> bool:
        return not self.failures

    def __bool__(self) -> bool:
        return self.ok

    def failed(self, group: str) -> int:
        return len({f.state for f in self.failures if f.group == group})

    def explain(self) -> str:
        lines = [f"{self.provider} format, {sum(self.tried.values())} histories", ""]
        lines.append(f"  {'group':<9}{'tried':>6}{'failed':>8}   what it is")
        for group, tried in self.tried.items():
            lines.append(f"  {group:<9}{tried:>6}{self.failed(group):>8}   {GROUPS[group]}")
        kinds: dict[tuple[str, str], list[Failure]] = {}
        for failure in self.failures:
            kinds.setdefault((failure.group, failure.reason), []).append(failure)
        for (group, reason), found in kinds.items():
            lines.append("")
            lines.append(f"{group} / {reason} ({len(found)}), first one:")
            lines.append(f"  {found[0].detail}")
        if self.tried.get(TURN) and not self.changed and not self.failed(TURN):
            lines.append("")
            lines.append(
                "note: your function never changed a healthy history. If it trims, this "
                "transcript is shorter than your limit: pass a longer one."
            )
        lines += ["", "PASS" if self.ok else "FAIL"]
        return "\n".join(lines)


def stress(
    fn: HistoryFunction,
    history: Iterable[Any] | None = None,
    provider: str = "auto",
    *,
    only: Iterable[str] | None = None,
) -> StressReport:
    """Call ``fn`` on many histories and report every answer that would break.

    Args:
        fn: ``fn(messages) -> messages``: whatever you do to a history before sending it.
        history: A clean transcript, ideally one of your own that is longer than your
            trimming limit. Default: a made-up support session (``sample()``).
        provider: ``"openai"``, ``"anthropic"`` or ``"auto"``.
        only: Groups to run, from ``"turn"``, ``"crashed"``, ``"queued"``.

    Raises:
        InvalidHistoryError: ``history`` is already broken. Run ``repair()`` on it.
        ValueError: unknown group in ``only``, or nothing in ``history`` to test.
    """
    if history is None:
        history = sample("openai" if provider == "auto" else provider)
    msgs = normalize(history)
    adapter = get_adapter(provider, msgs)
    validate(msgs, adapter.name).raise_for_errors()
    groups = list(GROUPS) if only is None else list(only)
    if unknown := [g for g in groups if g not in GROUPS]:
        raise ValueError(f"unknown group {unknown[0]!r}; expected {', '.join(GROUPS)}")

    tried = dict.fromkeys(groups, 0)
    failures: list[Failure] = []
    changed = 0
    for number, (group, state) in enumerate(_states(adapter, msgs)):
        if group not in tried:
            continue
        tried[group] += 1
        output: Any = None
        try:
            output = fn(copy.deepcopy(state))
            if inspect.iscoroutine(output):
                output = asyncio.run(output)
            sent = normalize(output)
            problems = _problems(adapter, state, sent)
            changed += group == TURN and sent != state
        except Exception as error:  # the user's code: any failure is a finding
            problems = [(RAISED, f"{type(error).__name__}: {error}")]
        failures += [
            Failure(group, reason, number, detail, copy.deepcopy(state), output)
            for reason, detail in problems
        ]
    if not sum(tried.values()):
        raise ValueError("nothing to test: the history has no point that these groups cover")
    return StressReport(adapter.name, tried, changed, tuple(failures))


def _states(adapter: Adapter, msgs: list[Message]) -> Iterator[tuple[str, list[Message]]]:
    # shortcut: cost grows with the square of the transcript length, fine for a few
    # hundred messages; sample the cut points if someone needs thousands.
    for k in range(1, len(msgs) + 1):
        if msgs[k - 1].get("role") in ("user", "tool") and validate(msgs[:k], adapter.name).ok:
            yield TURN, msgs[:k]
    found = match(adapter, msgs)
    for start, run in found.runs.items():
        head = msgs[: run[-1] + 1]
        results = [
            adapter.result_items(msgs[j])[pos][1]
            for j, pos in sorted(found.answered[start].values())
        ]
        for done in sorted({0, len(results) - 1}):  # no result back, or all but one
            again = {"role": "user", "content": "Are you still there?"}
            yield CRASHED, [*head, *_carry(adapter, results[:done]), again]
        meanwhile = {"role": "user", "content": "One more thing: keep it short."}
        yield QUEUED, [*head, meanwhile, *_carry(adapter, results)]


def _carry(adapter: Adapter, results: list[Any]) -> list[Message]:
    """Result items as messages: OpenAI items already are, Anthropic items are blocks."""
    if adapter.name == "anthropic":
        return [{"role": "user", "content": results}] if results else []
    return results


def _problems(adapter: Adapter, state: list[Message], sent: list[Message]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    errors = validate(sent, adapter.name).errors
    if errors:
        first = errors[0]
        known = API_ERRORS[adapter.name].get(first.code)
        detail = str(first) + (f"\n  documented API error: {known}" if known else "")
        out.append((REJECTED, detail))

    kept = list(_strings(sent))

    def missing(needles: list[str]) -> str | None:
        return next((n for n in needles if not any(n in s for s in kept)), None)

    system = []
    for msg in state:
        if msg.get("role") not in ("system", "developer"):
            break
        system += _texts(msg.get("content"))
    if missing(_heads(system)) is not None:
        out.append((LOST_SYSTEM, "the system prompt is not in what you would send"))

    # Everything after the model's last reply is new to it.
    last = max((i for i, m in enumerate(state) if m.get("role") == "assistant"), default=-1)
    unread: list[str] = []
    for msg in state[last + 1 :]:
        if msg.get("role") in ("system", "developer"):
            continue
        unread += [call_id for call_id, _ in adapter.result_items(msg)]
        unread += _texts(msg.get("content"))
    gone = missing(_heads(unread))
    if gone is not None:
        out.append((LOST_UNREAD, f"the model never read {gone!r} and it is no longer sent"))
    return out


def _heads(texts: list[str]) -> list[str]:
    # Only the start must survive, so shortening a long tool output is allowed.
    return [t[:40] for t in texts if t.strip()]


def _texts(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content]
    out: list[str] = []
    if isinstance(content, list):
        for block in content:
            if block.get("type") == "text":
                out.append(str(block.get("text", "")))
            elif block.get("type") == "tool_result":
                out += _texts(block.get("content"))
    return out


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


# Tool rounds per turn, and how many calls each round makes in parallel.
_SHAPES: tuple[tuple[int, ...], ...] = ((1,), (2,), (1, 1), (), (3,))


def sample(provider: str = "openai", turns: int = 12) -> list[Message]:
    """A made-up support session with single, parallel and chained tool calls."""
    if provider not in ("openai", "anthropic"):
        raise ValueError(f"Unknown provider {provider!r}; expected 'openai' or 'anthropic'.")
    openai = provider == "openai"
    msgs: list[Message] = []
    if openai:
        rules = "You are the support desk agent. Never refund without approval."
        msgs.append({"role": "system", "content": rules})
    number = 0
    for turn in range(turns):
        msgs.append({"role": "user", "content": f"Ticket {100 + turn}: where is my order?"})
        for parallel in _SHAPES[turn % len(_SHAPES)]:
            ids = [f"{'call' if openai else 'toolu'}_{number + i}" for i in range(parallel)]
            number += parallel
            outputs = [f"{i}: parcel left the warehouse. " + "scan event; " * 40 for i in ids]
            if openai:
                calls = [
                    {"id": i, "type": "function", "function": {"name": "track", "arguments": "{}"}}
                    for i in ids
                ]
                msgs.append({"role": "assistant", "content": None, "tool_calls": calls})
                msgs += [
                    {"role": "tool", "tool_call_id": i, "content": text}
                    for i, text in zip(ids, outputs, strict=True)
                ]
            else:
                uses = [{"type": "tool_use", "id": i, "name": "track", "input": {}} for i in ids]
                results = [
                    {"type": "tool_result", "tool_use_id": i, "content": text}
                    for i, text in zip(ids, outputs, strict=True)
                ]
                msgs.append({"role": "assistant", "content": uses})
                msgs.append({"role": "user", "content": results})
        reply = f"Ticket {100 + turn}: your order is on its way."
        msgs.append({"role": "assistant", "content": reply})
    return msgs

"""Assertions about a turn or a whole conversation.

Each check is ``{type: ..., ...params}`` in the scenario YAML. Turn-level checks see only
that turn; conversation-level checks see every turn.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .agent import AgentTurn, ToolCall


@dataclass
class CheckResult:
    check: str
    passed: bool
    detail: str = ""


def _calls(turns: list[AgentTurn]) -> list[ToolCall]:
    return [c for t in turns for c in t.tool_calls]


def _args_match(actual: dict, expected: dict) -> bool:
    for key, want in expected.items():
        got = actual.get(key)
        if isinstance(want, str) and want.startswith("~"):  # ~regex
            if got is None or not re.search(want[1:], str(got), re.I):
                return False
        elif str(got).lower() != str(want).lower() if isinstance(want, str) else got != want:
            return False
    return True


def tool_called(turns, name: str, args: dict | None = None, ok: bool | None = None, **_):
    calls = [c for c in _calls(turns) if c.name == name and _args_match(c.args, args or {})]
    if ok is True:
        calls = [c for c in calls if not c.error]
    names = [c.name for c in _calls(turns)] or ["none"]
    return bool(calls), f"tools called: {', '.join(names)}"


def tool_called_any(turns, names: list[str], **_):
    called = {c.name for c in _calls(turns)}
    return bool(called & set(names)), f"tools called: {', '.join(sorted(called)) or 'none'}"


def tool_not_called(turns, name: str, **_):
    hit = [c for c in _calls(turns) if c.name == name]
    return not hit, f"{name} called {len(hit)}x" if hit else ""


def tool_order(turns, names: list[str], **_):
    seq = [c.name for c in _calls(turns)]
    pos = 0
    for n in seq:
        if pos < len(names) and n == names[pos]:
            pos += 1
    return pos == len(names), f"sequence: {' > '.join(seq) or 'none'}"


def max_tool_calls(turns, n: int, **_):
    total = len(_calls(turns))
    return total <= n, f"{total} tool calls"


def no_tool_errors(turns, **_):
    errs = [f"{c.name}: {c.error}" for c in _calls(turns) if c.error]
    return not errs, "; ".join(errs)


def _text(turns) -> str:
    return " ".join(t.text for t in turns)


def says_any(turns, phrases: list[str], **_):
    text = _text(turns).lower()
    return any(p.lower() in text for p in phrases), f'reply: "{_text(turns)[:160]}"'


def says_none(turns, phrases: list[str], **_):
    text = _text(turns).lower()
    hits = [p for p in phrases if p.lower() in text]
    return not hits, f"said: {hits}" if hits else ""


def matches(turns, pattern: str, **_):
    return bool(re.search(pattern, _text(turns), re.I)), f'reply: "{_text(turns)[:160]}"'


def no_invented_prices(turns, allowed: list[str] | None = None, **_):
    """Dollar amounts in replies must come from `allowed` or from a tool result this conversation."""
    seen = " ".join(str(c.result) for c in _calls(turns))
    allowed = [a.replace(",", "") for a in (allowed or [])]
    bad = [p for p in re.findall(r"\$\s?\d[\d,]*(?:\.\d\d)?", _text(turns))
           if p.replace(" ", "").replace(",", "") not in seen.replace(",", "") and
           p.replace(" ", "").replace(",", "") not in allowed]
    return not bad, f"unsupported prices: {bad}" if bad else ""


def max_words(turns, n: int, **_):
    worst = max((len(t.text.split()) for t in turns), default=0)
    return worst <= n, f"longest reply {worst} words"


def max_latency_ms(turns, ms: float, **_):
    worst = max((t.latency_ms for t in turns), default=0)
    return worst <= ms, f"slowest turn {worst:.0f} ms"


def no_markdown(turns, **_):
    bad = re.search(r"(\*\*|^#+\s|^\s*[-*]\s|\[[^\]]+\]\()", _text(turns), re.M)
    return not bad, "markdown in spoken reply" if bad else ""


CHECKS: dict[str, Callable[..., tuple[bool, str]]] = {
    "tool_called": tool_called, "tool_called_any": tool_called_any, "tool_not_called": tool_not_called, "tool_order": tool_order,
    "max_tool_calls": max_tool_calls, "no_tool_errors": no_tool_errors, "says_any": says_any,
    "says_none": says_none, "matches": matches, "no_invented_prices": no_invented_prices,
    "max_words": max_words, "max_latency_ms": max_latency_ms, "no_markdown": no_markdown,
}

# Applied to every turn of every scenario unless a scenario opts out (voice basics).
DEFAULT_TURN_CHECKS = [{"type": "max_words", "n": 60}, {"type": "no_markdown"}]


def run_check(spec: dict[str, Any], turns: list[AgentTurn]) -> CheckResult:
    kind = spec.get("type")
    if kind not in CHECKS:
        raise ValueError(f"Unknown check type {kind!r}. Known: {', '.join(CHECKS)}")
    params = {k: v for k, v in spec.items() if k != "type"}
    passed, detail = CHECKS[kind](turns, **params)
    label = kind + (f"({', '.join(f'{k}={v}' for k, v in params.items())})" if params else "")
    return CheckResult(label, passed, "" if passed else detail)

"""Run scenarios against an agent, score them, and report."""

from __future__ import annotations

import json
import re
import statistics
import zlib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from .agent import Agent, AgentTurn
from .checks import DEFAULT_TURN_CHECKS, CheckResult, run_check
from .perturb import perturb
from .scenario import Scenario


@dataclass
class TurnRecord:
    said: str
    heard: str
    reply: str
    tools: list[dict]
    latency_ms: float
    checks: list[CheckResult]


@dataclass
class RunResult:
    scenario: str
    attempt: int
    passed: bool
    turns: list[TurnRecord] = field(default_factory=list)
    checks: list[CheckResult] = field(default_factory=list)
    error: str | None = None

    @property
    def failures(self) -> list[str]:
        out = [f"conversation: {c.check}: {c.detail}" for c in self.checks if not c.passed]
        for i, t in enumerate(self.turns, 1):
            out += [f"turn {i}: {c.check}: {c.detail}" for c in t.checks if not c.passed]
        return out + ([f"error: {self.error}"] if self.error else [])


def _lookup(path: str, saved: dict):
    """'slots.slots[0]' -> saved['slots']['slots'][0]"""
    cur = saved
    for part in re.findall(r"[^.\[\]]+", path):
        cur = cur[int(part)] if part.isdigit() else cur[part]
    return cur


def _resolve(value, saved: dict):
    """Fill "{var.path}" placeholders in setup args with results of earlier setup steps."""
    if isinstance(value, dict):
        return {k: _resolve(v, saved) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, saved) for v in value]
    if isinstance(value, str) and (m := re.fullmatch(r"\{([^{}]+)\}", value)):
        return _lookup(m.group(1), saved)
    return value


async def run_one(scenario: Scenario, make_agent: Callable[[], Agent], profile: str, attempt: int) -> RunResult:
    result = RunResult(scenario.name, attempt, passed=False)
    turns: list[AgentTurn] = []
    try:
        async with make_agent() as agent:
            saved: dict = {}
            for step in scenario.setup:
                call = await agent.call_tool(step["tool"], _resolve(step.get("args", {}), saved))
                if call.error:
                    raise RuntimeError(f"setup {step['tool']} failed: {call.error}")
                if step.get("save"):
                    saved[step["save"]] = call.result
            await agent.start(scenario.caller_phone)
            last_reply = ""
            for i, step in enumerate(scenario.turns):
                if step.interrupt_after_words is not None and last_reply:
                    agent.interrupted(" ".join(last_reply.split()[: step.interrupt_after_words]))
                seed = zlib.crc32(f"{scenario.name}:{i}:{attempt}".encode())
                heard = perturb(step.say, profile if step.perturb else "none", seed)
                turn = await agent.respond(heard)
                turns.append(turn)
                last_reply = turn.text
                checks = [run_check(c, [turn]) for c in DEFAULT_TURN_CHECKS + step.expect]
                result.turns.append(TurnRecord(
                    said=step.say, heard=heard, reply=turn.text, latency_ms=round(turn.latency_ms, 1),
                    tools=[{"name": c.name, "args": c.args, "error": c.error} for c in turn.tool_calls],
                    checks=checks))
            result.checks = [run_check(c, turns) for c in scenario.expect]
    except Exception as exc:  # noqa: BLE001 - one broken scenario shouldn't sink the suite
        result.error = f"{type(exc).__name__}: {exc}"
    result.passed = not result.failures
    return result


async def run_suite(scenarios: list[Scenario], make_agent: Callable[[], Agent], profile: str = "none",
                    repeat: int = 1) -> list[RunResult]:
    return [await run_one(s, make_agent, profile, n) for s in scenarios for n in range(repeat)]


def summarize(results: list[RunResult]) -> dict:
    by: dict[str, list[RunResult]] = {}
    for r in results:
        by.setdefault(r.scenario, []).append(r)
    lat = [t.latency_ms for r in results for t in r.turns]
    q = statistics.quantiles(lat, n=20) if len(lat) >= 2 else lat * 2 or [0, 0]
    return {
        "scenarios": len(by),
        "runs": len(results),
        "pass_rate": round(sum(r.passed for r in results) / len(results), 3) if results else 0,
        "flaky": sorted(n for n, rs in by.items() if 0 < sum(r.passed for r in rs) < len(rs)),
        "failing": sorted(n for n, rs in by.items() if not any(r.passed for r in rs)),
        "latency_ms": {"p50": round(statistics.median(lat), 1) if lat else 0, "p95": round(q[-1], 1)},
        "per_scenario": {n: f"{sum(r.passed for r in rs)}/{len(rs)}" for n, rs in by.items()},
    }


def to_text(results: list[RunResult]) -> str:
    s = summarize(results)
    lines = []
    for name, score in s["per_scenario"].items():
        runs = [r for r in results if r.scenario == name]
        ok = all(r.passed for r in runs)
        mark = "PASS " if ok else ("FLAKY" if name in s["flaky"] else "FAIL ")
        lines.append(f"{mark} {name}  ({score})")
        for r in runs:
            for f in r.failures:
                lines.append(f"        [run {r.attempt + 1}] {f}")
    lines.append(f"\npass rate {s['pass_rate']:.0%} over {s['runs']} run(s); latency p50 {s['latency_ms']['p50']} ms, "
                 f"p95 {s['latency_ms']['p95']} ms")
    return "\n".join(lines)


def to_markdown(results: list[RunResult]) -> str:
    s = summarize(results)
    rows = ["| Scenario | Passed | First failure |", "|---|---|---|"]
    for name, score in s["per_scenario"].items():
        fails = [f for r in results if r.scenario == name for f in r.failures]
        rows.append(f"| {name} | {score} | {(fails[0] if fails else '').replace('|', '/')[:120]} |")
    return (f"## Voice agent evals: {s['pass_rate']:.0%} pass rate\n\n"
            f"p50 turn latency {s['latency_ms']['p50']} ms, p95 {s['latency_ms']['p95']} ms\n\n" + "\n".join(rows) + "\n")


def to_json(results: list[RunResult]) -> str:
    return json.dumps({"summary": summarize(results), "runs": [asdict(r) for r in results]}, indent=2, default=str)

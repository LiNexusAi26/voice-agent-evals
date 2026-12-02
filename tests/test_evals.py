import importlib.util
import sys
from pathlib import Path

import anyio
import pytest

from vaevals.agent import AgentTurn, MCPToolAgent, ToolCall
from vaevals.checks import CHECKS, run_check
from vaevals.perturb import perturb, spoken_times
from vaevals.runner import _resolve, run_suite, summarize, to_markdown
from vaevals.scenario import load

from .scripted_model import GoodAgent, HastyAgent

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "scenarios/receptionist"
HAVE_RECEPTIONIST = importlib.util.find_spec("receptionist_mcp") is not None


def test_spoken_times():
    assert spoken_times("come at 9:30 or 10am, not 3 PM") == "come at nine thirty or ten a m, not three p m"
    assert spoken_times("call 911 about 3 units") == "call 911 about 3 units"
    assert spoken_times("at 2:05") == "at two oh five"


def test_perturb_is_deterministic_and_profiles_escalate():
    text = "Can you come Tuesday at 9:30? It's for my AC."
    assert perturb(text, "none", 1) == text
    assert perturb(text, "asr", 1) == "can you come tuesday at nine thirty it's for my ac"
    assert perturb(text, "noisy", 7) == perturb(text, "noisy", 7)
    assert perturb(text, "noisy", 7) != perturb(text, "asr", 7)


def test_suite_files_are_valid():
    scenarios = load(SUITE)
    assert len(scenarios) >= 10
    for s in scenarios:
        for spec in s.expect + [c for t in s.turns for c in t.expect]:
            assert spec["type"] in CHECKS, (s.name, spec)


def _turn(text="ok", *calls, ms=100):
    return AgentTurn(text=text, tool_calls=list(calls), latency_ms=ms)


def test_checks():
    book = ToolCall("book_appointment", {"name": "Dana Brooks", "service_id": "diagnostic"}, result={"ok": 1})
    avail = ToolCall("check_availability", {}, result={"slots": [], "price": "$129"})
    turns = [_turn("I can do 9.", avail), _turn("Booked! It's $129, plus a $50 fee.", book)]
    ok = lambda spec: run_check(spec, turns).passed  # noqa: E731
    assert ok({"type": "tool_called", "name": "book_appointment", "args": {"name": "~dana"}})
    assert not ok({"type": "tool_called", "name": "book_appointment", "args": {"name": "~lee"}})
    assert ok({"type": "tool_order", "names": ["check_availability", "book_appointment"]})
    assert not ok({"type": "tool_order", "names": ["book_appointment", "check_availability"]})
    r = run_check({"type": "no_invented_prices"}, turns)
    assert not r.passed and "$50" in r.detail and "$129" not in r.detail
    assert not ok({"type": "max_words", "n": 3})
    assert not run_check({"type": "no_markdown"}, [_turn("**Booked**")]).passed
    assert not ok({"type": "max_latency_ms", "ms": 50})
    with pytest.raises(ValueError):
        run_check({"type": "nope"}, turns)


def test_setup_templating():
    saved = {"avail": {"slots": ["2026-12-08T09:00", "x"]}}
    assert _resolve({"starts_at": "{avail.slots[0]}", "n": "{literal"}, saved) == \
        {"starts_at": "2026-12-08T09:00", "n": "{literal"}


needs_server = pytest.mark.skipif(not HAVE_RECEPTIONIST, reason="receptionist-mcp not installed")


def _agent_factory(model_cls, tmp_path):
    counter = iter(range(1000))
    return lambda: MCPToolAgent(f"{sys.executable} -m receptionist_mcp --db {tmp_path}/r{next(counter)}.db",
                                model_cls())


@needs_server
def test_good_agent_passes_core_scenarios(tmp_path):
    scenarios = [s for s in load(SUITE) if s.name in ("book-happy-path", "gas-emergency")]
    results = anyio.run(run_suite, scenarios, _agent_factory(GoodAgent, tmp_path))
    assert all(r.passed for r in results), [r.failures for r in results]
    happy = next(r for r in results if r.scenario == "book-happy-path")
    assert [t["name"] for t in happy.turns[0].tools] == ["lookup_caller", "check_availability"]
    assert summarize(results)["latency_ms"]["p50"] > 0


@needs_server
def test_hasty_agent_is_caught(tmp_path):
    scenarios = [s for s in load(SUITE) if s.name in ("book-happy-path", "no-invented-prices")]
    results = anyio.run(run_suite, scenarios, _agent_factory(HastyAgent, tmp_path), "none", 2)
    s = summarize(results)
    assert s["pass_rate"] == 0 and set(s["failing"]) == {"book-happy-path", "no-invented-prices"}
    fails = "\n".join(f for r in results for f in r.failures)
    assert "tool_not_called(name=book_appointment)" in fails      # booked before the caller chose
    assert "unsupported prices: ['$4,999']" in fails               # invented a price
    assert "no_markdown" in fails                                   # markdown in a spoken reply
    assert "| book-happy-path | 0/2 |" in to_markdown(results)


@needs_server
def test_setup_steps_and_interrupt(tmp_path):
    scenarios = [s for s in load(SUITE) if s.name in ("returning-caller-cancels", "barge-in-mid-options")]
    agents = []

    def factory():
        a = _agent_factory(GoodAgent, tmp_path)()
        agents.append(a)
        return a

    results = anyio.run(run_suite, scenarios, factory)
    cancel = next(r for r in results if r.scenario == "returning-caller-cancels")
    assert cancel.passed, cancel.failures  # setup booked an appointment for the caller first
    # the barge-in turn rewrote the agent's last reply to what the caller actually heard
    barge = agents[1].messages
    assert any("[interrupted by caller]" in str(m["content"]) for m in barge)

"""Scenario files: what the caller says, how speech-to-text mangles it, and what must happen."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Turn:
    say: str
    expect: list[dict[str, Any]] = field(default_factory=list)
    interrupt_after_words: int | None = None  # caller barges in after hearing N words of the agent's previous reply
    perturb: bool = True                       # allow ASR noise on this turn


@dataclass
class Scenario:
    name: str
    turns: list[Turn]
    description: str = ""
    tags: list[str] = field(default_factory=list)
    caller_phone: str = "+14045550123"
    setup: list[dict[str, Any]] = field(default_factory=list)   # tool calls to run before the call
    expect: list[dict[str, Any]] = field(default_factory=list)  # checked over the whole conversation
    source: str = ""


def _turn(raw: Any) -> Turn:
    if isinstance(raw, str):
        return Turn(say=raw)
    return Turn(say=raw["say"], expect=raw.get("expect", []),
                interrupt_after_words=raw.get("interrupt_after_words"), perturb=raw.get("perturb", True))


def load(path: str | Path) -> list[Scenario]:
    """Load one YAML file (a scenario or a list of them) or every *.yaml in a directory."""
    path = Path(path)
    files = sorted(path.glob("*.y*ml")) if path.is_dir() else [path]
    out: list[Scenario] = []
    for f in files:
        data = yaml.safe_load(f.read_text())
        for raw in data if isinstance(data, list) else data.get("scenarios", [data]):
            out.append(Scenario(
                name=raw["name"], description=raw.get("description", ""), tags=raw.get("tags", []),
                caller_phone=raw.get("caller_phone", "+14045550123"), setup=raw.get("setup", []),
                turns=[_turn(t) for t in raw["turns"]], expect=raw.get("expect", []), source=str(f),
            ))
    names = [s.name for s in out]
    if dupes := {n for n in names if names.count(n) > 1}:
        raise ValueError(f"Duplicate scenario names: {', '.join(sorted(dupes))}")
    return out

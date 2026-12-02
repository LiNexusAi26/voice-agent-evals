"""vaevals: scenario evals for tool-using voice agents.

    vaevals run scenarios/receptionist --server "receptionist-mcp --db /tmp/eval.db"
    vaevals run scenarios/receptionist --server ... --asr noisy --repeat 5 --format markdown
    vaevals list scenarios/receptionist
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
import tempfile
from pathlib import Path

from .agent import MCPToolAgent, anthropic_model
from .perturb import PROFILES
from .runner import run_suite, summarize, to_json, to_markdown, to_text
from .scenario import load


def fresh_db_server(server: str) -> str:
    """Replace {db} in the server command with a new temp file so each run starts clean."""
    if "{db}" not in server:
        return server
    return server.replace("{db}", shlex.quote(str(Path(tempfile.mkdtemp()) / "eval.db")))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="vaevals")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("path", type=Path)
    r.add_argument("--server", required=True,
                   help='MCP server command or URL. Use {db} for a fresh temp DB per run, e.g. "receptionist-mcp --db {db}"')
    r.add_argument("--model", default="claude-sonnet-5-5")
    r.add_argument("--system-prompt", type=Path, help="file; defaults to the MCP server's instructions")
    r.add_argument("--asr", choices=sorted(PROFILES), default="none", help="speech-to-text noise profile")
    r.add_argument("--repeat", type=int, default=1, help="runs per scenario, to measure flakiness")
    r.add_argument("--only", action="append", default=[], help="scenario name or tag")
    r.add_argument("--format", choices=["text", "markdown", "json"], default="text")
    r.add_argument("-o", "--output", type=Path)
    r.add_argument("--min-pass-rate", type=float, default=1.0)
    ls = sub.add_parser("list")
    ls.add_argument("path", type=Path)
    args = p.parse_args(argv)

    scenarios = load(args.path)
    if args.cmd == "list":
        for s in scenarios:
            print(f"{s.name:32} {len(s.turns)} turn(s)  [{', '.join(s.tags)}]  {s.description}")
        return 0
    if args.only:
        scenarios = [s for s in scenarios if s.name in args.only or set(s.tags) & set(args.only)]

    model = anthropic_model(args.model)
    system = args.system_prompt.read_text() if args.system_prompt else None
    results = asyncio.run(run_suite(scenarios, lambda: MCPToolAgent(fresh_db_server(args.server), model, system),
                                    args.asr, args.repeat))
    out = {"text": to_text, "markdown": to_markdown, "json": to_json}[args.format](results)
    if args.output:
        args.output.write_text(out)
        print(to_text(results))
    else:
        print(out)
    return 0 if summarize(results)["pass_rate"] >= args.min_pass_rate else 1


if __name__ == "__main__":
    sys.exit(main())

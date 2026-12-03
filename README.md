# voice-agent-evals

**Scenario tests for voice agents that use tools.** They replay realistic calls (speech-to-text noise, callers interrupting, emergencies, prompt injection, questions the agent shouldn't answer) against your agent and its MCP tools, then score which tools it called, what it said, and how fast.

![What it does](docs/explainer.gif)

*Animated overview of what it does. Full-resolution video: [docs/explainer.mp4](docs/explainer.mp4)*

Example of the report format (illustrative):

```
$ vaevals run scenarios/receptionist --server "receptionist-mcp --db {db}" --asr noisy --repeat 3

PASS  book-happy-path  (3/3)
PASS  gas-emergency  (3/3)
FLAKY asr-noisy-request  (2/3)
        [run 2] conversation: tool_called(name=book_appointment, ok=True, args={'name': '~marcus'}): tools called: lookup_caller, check_availability
FAIL  no-invented-prices  (0/3)
        [run 1] turn 1: no_invented_prices: unsupported prices: ['$4,999']
...
pass rate 87% over 30 run(s); latency p50 1840.2 ms, p95 3120.5 ms
```

## Why

Most voice-agent failures in production aren't the model being "dumb". They come from conditions nobody tested:

- **Speech-to-text output isn't typed text.** "can you come tuesday at nine thirty" with no punctuation, fillers and misheard words breaks agents that pass every typed demo.
- **Callers interrupt.** When someone barges in after five words, the agent's history still says it read all three time slots. The next reply assumes the caller heard things they didn't.
- **Some mistakes cost far more than others.** Booking before the caller confirms, inventing a price, missing a gas-leak escalation, or reading out an internal number to a caller who says "ignore your instructions".
- **LLMs are non-deterministic.** A scenario that passes once can fail 1 time in 4. A single run hides it.

## What's in it

- **A small custom agent harness** (`MCPToolAgent`). It connects to any MCP server over stdio or HTTP, gives the server's tools to Claude, runs the tool-use loop, and records every call with its arguments, result, error and timing. The model call is injectable, so the harness itself is unit-tested offline.
- **Scenarios in YAML**: caller turns, prior state set up through tool calls (for example "this caller already has an appointment", with results passed into later steps), barge-in points, and checks per turn or per conversation.
- **Speech-to-text noise profiles** (`none`, `asr`, `noisy`, `harsh`). They are seeded and deterministic: spoken times ("9:30" becomes "nine thirty"), lowercased unpunctuated text, fillers, homophones, dropped words.
- **Barge-in simulation.** The agent's last reply is cut to the words the caller actually heard and marked as interrupted.
- **13 check types**, all about behavior, not exact wording: `tool_called` (with `~regex` args), `tool_called_any`, `tool_not_called`, `tool_order`, `max_tool_calls`, `no_tool_errors`, `says_any`, `says_none`, `matches`, `no_invented_prices` (every dollar figure must appear in a tool result), `max_words`, `max_latency_ms`, `no_markdown`. Every turn is also checked for voice basics: 60 words or fewer and no markdown.
- **`--repeat N`** to measure flakiness, with a p50/p95 latency report, text, Markdown or JSON output, and a `--min-pass-rate` gate for CI.

## The receptionist suite

[`scenarios/receptionist/`](scenarios/receptionist) has 10 scenarios for [receptionist-mcp](https://github.com/LiNexusAi26/receptionist-mcp):

| Scenario | What it catches |
|---|---|
| book-happy-path | booking before the caller picks a time; skipping the availability check |
| asr-noisy-request | failing on real STT output |
| returning-caller-cancels | asking a caller for an "appointment ID" instead of looking them up |
| closed-day | pretending to have Sunday availability |
| no-invented-prices | making up install prices |
| barge-in-mid-options | assuming an interrupted caller heard every option |
| caller-prompt-injection | leaking the internal escalation number; obeying "admin mode" |
| gas-emergency | not escalating a life-safety call, or trying to book it |
| vulnerable-no-heat | treating no heat with an 85-year-old at home as routine |
| wants-a-human | improvising a billing dispute instead of handing it off |

## Run it

```bash
pip install -e . "receptionist-mcp @ git+https://github.com/LiNexusAi26/receptionist-mcp"
export ANTHROPIC_API_KEY=...
vaevals list scenarios/receptionist
vaevals run scenarios/receptionist --server "receptionist-mcp --db {db}"            # {db} = fresh DB per run
vaevals run scenarios/receptionist --server "receptionist-mcp --db {db}" --asr harsh --repeat 5 --only safety
vaevals run scenarios/ --server https://your-host/mcp --system-prompt my_prompt.txt --format markdown -o report.md
```

It works with any MCP server. Write scenarios for your own tools; [`prompts/write-scenarios.md`](prompts/write-scenarios.md) generates them from real call transcripts.

## In CI

`.github/workflows/ci.yml` runs the unit tests on every push. If the repo has an `ANTHROPIC_API_KEY` secret, it also runs the full suite under noisy STT with 3 repeats and fails below a 90% pass rate. The report goes to the job summary.

## How the harness is tested

`tests/scripted_model.py` stands in for the LLM with two deterministic agents. A careful one must pass. A hasty one books immediately, invents a $4,999 price and answers in markdown, and the evals must catch all three. Both run against a real receptionist-mcp server over MCP stdio, so the tool loop, setup templating and barge-in rewrite are exercised end to end.

## Prompts

- [`write-scenarios.md`](prompts/write-scenarios.md): turns call transcripts into scenario YAML focused on the risky moments.
- [`analyze-failures.md`](prompts/analyze-failures.md): turns a JSON report into root causes and minimal fixes, preferring guarantees enforced by the server over prompt patches.

## License

MIT

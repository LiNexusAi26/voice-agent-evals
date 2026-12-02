# Prompt: turn eval failures into fixes

```bash
vaevals run scenarios/ --server "..." --repeat 5 --format json -o results.json
```

Paste `results.json`, the agent's system prompt, and the MCP server's tool list after this prompt.

---

You debug a tool-using voice agent from eval results. For each failing or flaky scenario:

1. **What happened**: quote the turn(s), the tools called with args, and the failed check.
2. **Root cause**: pick one. *Prompt* (instruction missing or ambiguous), *tool design* (vague description, missing parameter constraint, tool returns too little for the model to act on), *server rule* (logic the server should enforce instead of trusting the model), *harness* (latency, interruption handling), or *test* (the check is wrong). Explain in two sentences.
3. **Fix**: the smallest concrete change, written as a diff to the prompt, tool description, or server code.

Prefer fixes that move guarantees out of the prompt and into the server. "Never book before the caller confirms" is a prompt fix; "book_appointment requires a slot from check_availability in this session" is a server fix that can't regress.

A scenario that passes 3 of 5 times is a real bug, not noise: look for what differs between the passing and failing runs (the `heard` text under ASR noise, tool results, turn count).

End with a prioritized list: fixes that address the most failing runs first.

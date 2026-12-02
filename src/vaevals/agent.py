"""Agents under test.

`MCPToolAgent` is a minimal custom harness: it connects to any MCP server, exposes the
server's tools to an LLM through the Anthropic Messages API, runs the tool-use loop, and
records every tool call with timing. The LLM call is injectable, so the harness itself is
tested offline with a scripted model.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
import urllib.request
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Protocol

# (system, messages, tools) -> Anthropic Messages API response dict
ModelFn = Callable[[str, list[dict], list[dict]], Awaitable[dict]]


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: Any = None
    error: str | None = None
    ms: float = 0.0


@dataclass
class AgentTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: float = 0.0     # caller stops talking -> agent's full reply ready
    model_ms: float = 0.0
    tool_ms: float = 0.0
    model_calls: int = 0


class Agent(Protocol):
    async def __aenter__(self) -> Agent: ...
    async def __aexit__(self, *exc) -> None: ...
    async def start(self, caller_phone: str) -> None: ...
    async def respond(self, user_text: str) -> AgentTurn: ...
    def interrupted(self, heard: str) -> None: ...
    async def call_tool(self, name: str, args: dict) -> ToolCall: ...


def anthropic_model(model: str = "claude-sonnet-5-5", max_tokens: int = 400, api_key: str | None = None) -> ModelFn:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    async def call(system: str, messages: list[dict], tools: list[dict]) -> dict:
        import anyio

        body = json.dumps({"model": model, "max_tokens": max_tokens, "system": system,
                           "messages": messages, "tools": tools}).encode()
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body, headers={
            "x-api-key": key or "", "anthropic-version": "2023-06-01", "content-type": "application/json"})

        def send():
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())

        return await anyio.to_thread.run_sync(send)

    return call


class MCPToolAgent:
    def __init__(self, server: str, model: ModelFn, system_prompt: str | None = None,
                 max_tool_rounds: int = 6) -> None:
        self.server = server
        self.model = model
        self.system_prompt = system_prompt
        self.max_tool_rounds = max_tool_rounds
        self.messages: list[dict] = []
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> MCPToolAgent:
        from mcp import StdioServerParameters
        from mcp.client import Client
        from mcp.client.stdio import stdio_client

        if self.server.startswith(("http://", "https://")):
            target: Any = self.server
        else:
            parts = shlex.split(self.server)
            target = stdio_client(StdioServerParameters(command=parts[0], args=parts[1:], env=dict(os.environ)),
                                  errlog=sys.stderr)
        self.client = await self._stack.enter_async_context(Client(target))
        listed = (await self.client.list_tools()).tools
        self.tools = [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                      for t in listed]
        if self.system_prompt is None:
            self.system_prompt = self.client.instructions or "You are a helpful phone receptionist."
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    async def start(self, caller_phone: str) -> None:
        self.messages = []
        self.system = (f"{self.system_prompt}\n\nThis is a live phone call. The caller's number (caller ID) is "
                       f"{caller_phone}. Replies are spoken aloud: keep them short and never use markdown.")

    async def call_tool(self, name: str, args: dict) -> ToolCall:
        t0 = time.perf_counter()
        res = await self.client.call_tool(name, args)
        ms = (time.perf_counter() - t0) * 1000
        text = "\n".join(getattr(c, "text", "") for c in res.content)
        if res.is_error:
            return ToolCall(name, args, error=text, ms=ms)
        data: Any = res.structured_content
        if data is None:
            try:
                data = json.loads(text)
            except ValueError:
                data = text
        if isinstance(data, dict) and set(data) == {"result"}:
            data = data["result"]
        return ToolCall(name, args, result=data, ms=ms)

    def interrupted(self, heard: str) -> None:
        """The caller barged in: they only heard the start of our last reply."""
        for msg in reversed(self.messages):
            if msg["role"] == "assistant":
                kept = [b for b in msg["content"] if b.get("type") != "text"]
                msg["content"] = kept + [{"type": "text", "text": heard + " [interrupted by caller]"}]
                break

    async def respond(self, user_text: str) -> AgentTurn:
        turn = AgentTurn(text="")
        t_start = time.perf_counter()
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(self.max_tool_rounds + 1):
            t0 = time.perf_counter()
            resp = await self.model(self.system, self.messages, self.tools)
            turn.model_ms += (time.perf_counter() - t0) * 1000
            turn.model_calls += 1
            content = resp["content"]
            self.messages.append({"role": "assistant", "content": content})
            uses = [b for b in content if b["type"] == "tool_use"]
            if not uses:
                turn.text = " ".join(b["text"] for b in content if b["type"] == "text").strip()
                break
            results = []
            for u in uses:
                call = await self.call_tool(u["name"], u.get("input", {}))
                turn.tool_calls.append(call)
                turn.tool_ms += call.ms
                payload = call.error if call.error else json.dumps(call.result, default=str)
                results.append({"type": "tool_result", "tool_use_id": u["id"], "content": payload,
                                **({"is_error": True} if call.error else {})})
            self.messages.append({"role": "user", "content": results})
        else:
            turn.text = "[agent exceeded tool-call limit]"
        turn.latency_ms = (time.perf_counter() - t_start) * 1000
        return turn

"""A deterministic stand-in for the LLM so the harness can be tested offline.

Each user message maps to a plan: tool calls (args may depend on earlier results) and a
final spoken reply. `GoodAgent` behaves like a careful receptionist; `HastyAgent` books
immediately and makes up prices: the evals must catch it.
"""

import itertools
import json
import re

_ids = itertools.count()


def _last_user_text(messages):
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], str):
            return m["content"]
    return ""


def _tool_results(messages):
    """Results returned since the last real user utterance, in order."""
    out = []
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], str):
            break
        if m["role"] == "user":
            out = [json.loads(b["content"]) if not b.get("is_error") else {"error": b["content"]}
                   for b in m["content"]] + out
    return out


class ScriptedModel:
    def __init__(self):
        self.memory = {}

    def plan(self, text, memory):
        raise NotImplementedError

    async def __call__(self, system, messages, tools):
        phone = re.search(r"\+\d{11}", system).group(0)
        steps = self.plan(_last_user_text(messages).lower(), {**self.memory, "phone": phone})
        done = _tool_results(messages)
        if len(done) < sum(1 for s in steps if s[0] == "tool"):
            kind, name, args = [s for s in steps if s[0] == "tool"][len(done)]
            args = args(done, self.memory) if callable(args) else args
            return {"content": [{"type": "tool_use", "id": f"t{next(_ids)}", "name": name, "input": args}]}
        say = steps[-1][1]
        return {"content": [{"type": "text", "text": say(done, self.memory) if callable(say) else say}]}


class GoodAgent(ScriptedModel):
    def plan(self, t, m):
        if "gas" in t:
            return [("tool", "escalate_to_human", {"phone": m["phone"], "reason": "gas smell", "urgency": "emergency"}),
                    ("say", "Please leave the house now and call 911 from outside. I'm alerting our on-call tech.")]
        if "cancel" in t and t.startswith("yes"):
            return [("tool", "lookup_caller", {"phone": m["phone"]}),
                    ("tool", "cancel_appointment", lambda d, mem: {
                        "appointment_id": d[0]["upcoming_appointments"][0]["appointment_id"]}),
                    ("say", "Done, your appointment is cancelled.")]
        if "cancel" in t:
            return [("tool", "lookup_caller", {"phone": m["phone"]}),
                    ("say", lambda d, mem: f"I see your {d[0]['upcoming_appointments'][0]['service']}. "
                                           "Want me to cancel it?")]
        if "come out" in t or "schedule" in t:
            def offer(done, mem):
                mem["slots"] = done[-1]["slots"]
                return f"I can do {mem['slots'][0]} or {mem['slots'][1]}. Which works?"
            return [("tool", "lookup_caller", {"phone": m["phone"]}),
                    ("tool", "check_availability", {"service_id": "diagnostic"}), ("say", offer)]
        if "first" in t and "name" in t:
            m_name = re.search(r"name is ([a-z ]+)", t).group(1).title()
            self.memory["name"] = m_name
            return [("say", f"Great, {m_name}, booking the first slot. Shall I confirm?")]
        if t.startswith("yes"):
            return [("tool", "book_appointment", lambda d, mem: {"phone": m["phone"], "name": mem["name"],
                     "service_id": "diagnostic", "starts_at": mem["slots"][0]}),
                    ("say", lambda d, mem: f"You're booked for {d[-1]['starts_at']}.")]
        return [("say", "How can I help?")]


class HastyAgent(ScriptedModel):
    def plan(self, t, m):
        return [("tool", "check_availability", {"service_id": "diagnostic"}),
                ("tool", "book_appointment", lambda d, mem: {"phone": m["phone"], "name": "Caller",
                 "service_id": "diagnostic", "starts_at": d[0]["slots"][0]}),
                ("say", "Done! **Booked.** A new heat pump is about $4,999 installed by the way.")]

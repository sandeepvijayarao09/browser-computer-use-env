"""LLM agent: reads the goal + accessibility tree, emits one text action per step.

Backend is pluggable. `ClaudeCLIBackend` shells out to the Claude Code CLI in print mode with tools disabled
(`claude -p --model haiku --tools ""`), so the model only sees the prompt and can only answer with text.
Tests use `ScriptedBackend`.
"""
from __future__ import annotations

import json
import re
import subprocess

from .actions import ACTION_NAMES

SYSTEM = """You are a computer-use agent operating a web page through a text interface.
Each turn you get the GOAL, the page's accessibility tree (only elements currently on screen; scroll to see
more) and your recent actions. Reply with exactly ONE action on one line, nothing else:
  click(BID)                click element [BID]
  type(BID, "text")         replace the contents of textbox [BID] with text
  select(BID, "option")     choose an option of combobox [BID]
  scroll(N)                 scroll down N pixels (negative = up), e.g. scroll(450)
  press("Enter")            press a key
  noop()                    do nothing
Rules: the first submission (Submit / Send / Save / Place order / Confirm / Sign in) ends the episode and is
graded, so only submit when everything required is done. Use values exactly as written in the goal or page."""

_ACT = re.compile(r"\b(" + "|".join(ACTION_NAMES) + r")\(.*\)")


class ClaudeCLIBackend:
    def __init__(self, model: str = "haiku", timeout: int = 60):
        self.model = model
        self.timeout = timeout
        self.cost_usd = 0.0
        self.calls = 0
        self.timeouts = 0
        self.errors = 0

    def __call__(self, prompt: str) -> str:
        cmd = ["claude", "-p", "--model", self.model, "--tools", "", "--system-prompt", SYSTEM,
               "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
        self.calls += 1
        out = None
        for _ in range(2):  # one retry on timeout; a hung call must not kill the whole baseline run
            try:
                out = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout)
                break
            except subprocess.TimeoutExpired:
                self.timeouts += 1
        if out is None:
            return ""
        try:
            data = json.loads(out.stdout)
        except ValueError:
            self.errors += 1
            return ""
        self.cost_usd += float(data.get("total_cost_usd") or 0)
        if data.get("is_error"):
            self.errors += 1
            return ""
        return str(data.get("result") or "")


class ScriptedBackend:
    """Returns canned replies in order (for tests)."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls = 0
        self.cost_usd = 0.0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        return self.replies.pop(0) if self.replies else "noop()"


def extract_action(reply: str) -> str | None:
    for line in reply.strip().splitlines():
        m = _ACT.search(line.strip().strip("`"))
        if m:
            return m.group(0)
    return None


class LLMAgent:
    def __init__(self, backend=None, history: int = 8):
        self.backend = backend or ClaudeCLIBackend()
        self.history_len = history

    def reset(self, env):
        self.goal = env.task.goal(env.params)
        self.max_steps = env.max_steps
        self.history: list[str] = []
        self.step_i = 0
        self.unparsed = 0

    def act(self, obs, info):
        if info.get("action_error") and self.history:
            self.history[-1] += f"  -> ERROR: {info['action_error']}"
        self.step_i += 1
        hist = "\n".join(self.history[-self.history_len:]) or "(none)"
        prompt = (f"GOAL: {self.goal}\nSTEP: {self.step_i} of {self.max_steps}\n\nRECENT ACTIONS:\n{hist}\n\n"
                  f"ACCESSIBILITY TREE:\n{obs['axtree']}\n\nYour single next action:")
        action = extract_action(self.backend(prompt))
        if action is None:
            self.unparsed += 1
            action = "noop()"
        self.history.append(action)
        return action

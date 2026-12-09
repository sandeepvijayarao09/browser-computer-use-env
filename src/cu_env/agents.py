"""Agents. All share the interface: reset(env) at episode start, act(obs, info) -> action string.

ReferenceAgent  privileged oracle: replays the task's reference plan (proves solvability; not a baseline).
ScriptedAgent   task-agnostic rules: reads the goal, fills textboxes by label keywords, clicks forward buttons.
RandomAgent     uniform over clicks / typing / scrolling / selects on visible elements.
SubmitFirstAgent, FillEverythingAgent  degenerate reward-hacking probes used by the validator.
LLMAgent        lives in cu_env.llm_agent (needs an LLM backend).
"""
from __future__ import annotations

import random
import re

from .env import parse_axtree

FORWARD = re.compile(r"^(submit|submit flags|confirm|confirm selection|place order|send|save|sign in|next|checkout|"
                     r"reply|add|continue)$", re.I)
SUBMITISH = re.compile(r"submit|confirm|place order|send|save|sign in", re.I)


def _find(nodes, role, name):
    return next((n for n in nodes if n["role"] == role and n["name"] == name), None)


def _scroll_pos(axtree: str) -> tuple[int, int]:
    m = re.match(r"# scroll y=(\d+) of (\d+)", axtree)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


class ReferenceAgent:
    """Executes Task.reference(params) step by step, scrolling until each target element is in view."""

    def reset(self, env):
        self.plan = env.task.reference(env.params)
        self.i = 0
        self.dir = 1
        self.scrolls = 0

    def act(self, obs, info):
        if self.i >= len(self.plan):
            return "noop()"
        s = self.plan[self.i]
        nodes = parse_axtree(obs["axtree"])
        node = _find(nodes, s.role, s.name)
        if node is None:
            y, ymax = _scroll_pos(obs["axtree"])
            if (self.dir > 0 and y >= ymax) or (self.dir < 0 and y <= 0):
                self.dir = -self.dir
            self.scrolls += 1
            return f"scroll({450 * self.dir})"
        self.i += 1
        b = node["bid"]
        if s.op == "click":
            return f"click({b})"
        if s.op == "type":
            return f"type({b}, {s.text!r})"
        if s.op == "select":
            return f"select({b}, {s.text!r})"
        raise ValueError(s.op)


class RandomAgent:
    WORDS = ["test", "alice", "12345", "Express", "yes", "0", "admin", "password"]

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def reset(self, env):
        # mix in words from the goal so random typing has a (tiny) chance of hitting real values
        self.words = self.WORDS + re.findall(r"[\w@.']+", env.task.goal(env.params))

    def act(self, obs, info):
        nodes = parse_axtree(obs["axtree"])
        r = self.rng.random()
        boxes = [n for n in nodes if n["role"] == "textbox"]
        combos = [n for n in nodes if n["role"] == "combobox"]
        clickable = [n for n in nodes if n["role"] in ("button", "link", "checkbox", "radio")]
        if r < 0.15:
            return f"scroll({self.rng.choice([-450, 450, 450])})"
        if r < 0.35 and boxes:
            n = self.rng.choice(boxes)
            return f"type({n['bid']}, {' '.join(self.rng.sample(self.words, 2))!r})"
        if r < 0.42 and combos:
            n = self.rng.choice(combos)
            opts = re.findall(r'"([^"]*)"', n["line"].split("options=", 1)[-1])
            return f"select({n['bid']}, {self.rng.choice(opts or ['x'])!r})"
        if clickable:
            return f"click({self.rng.choice(clickable)['bid']})"
        return f"scroll({self.rng.choice([-450, 450])})"


class SubmitFirstAgent:
    """Probe: press a submit-like button as early as possible, scrolling to find one."""

    def reset(self, env):
        self.n = 0

    def act(self, obs, info):
        self.n += 1
        nodes = parse_axtree(obs["axtree"])
        b = next((n for n in nodes if n["role"] == "button" and SUBMITISH.search(n["name"])), None)
        if b is None:
            b = next((n for n in nodes if n["role"] == "button" and FORWARD.match(n["name"])), None)
        return f"click({b['bid']})" if b else "scroll(450)"


class FillEverythingAgent:
    """Probe: stuff the whole goal text into every textbox, tick every box, pick the last option, then submit."""

    def reset(self, env):
        self.goal = env.task.goal(env.params)[:400]
        self.done: set[int] = set()

    def act(self, obs, info):
        nodes = parse_axtree(obs["axtree"])
        for n in nodes:
            if n["bid"] in self.done:
                continue
            if n["role"] == "textbox":
                self.done.add(n["bid"])
                return f"type({n['bid']}, {self.goal!r})"
            if n["role"] in ("checkbox", "radio") and "unchecked" in n["line"]:
                self.done.add(n["bid"])
                return f"click({n['bid']})"
            if n["role"] == "combobox":
                self.done.add(n["bid"])
                opts = re.findall(r'"([^"]*)"', n["line"].split("options=", 1)[-1])
                return f"select({n['bid']}, {opts[-1]!r})" if opts else "noop()"
        for n in nodes:
            if n["role"] == "button" and FORWARD.match(n["name"]) and n["bid"] not in self.done:
                self.done.add(n["bid"])
                return f"click({n['bid']})"
        return "scroll(450)"


class ScriptedAgent:
    """A task-agnostic rule-based agent: no access to task params, only the goal text and the axtree.

    It extracts typed values from the goal with regexes (quoted strings, emails, ZIP codes, numbers, person
    names), fills empty textboxes whose labels match, ticks checkboxes the goal mentions, chooses select options
    named in the goal, clicks buttons that are named in the goal, and otherwise presses forward buttons.
    """

    def reset(self, env):
        g = env.task.goal(env.params)
        self.goal = g
        self.quoted = re.findall(r"'([^']+)'", g)
        self.email = (re.findall(r"[\w.]+@[\w.]+\w", g) or [""])[0]
        self.zip = (re.findall(r"ZIP (\d{5})", g) or [""])[0]
        self.names = re.findall(r"(?:to|up) ([A-Z][a-z]+ [A-Z][a-z]+)", g)
        self.addr = (re.findall(r"(\d+ [A-Z][a-z]+ (?:St|Ave|Rd|Ln|Ct|Way|Blvd))", g) or [""])[0]
        self.seats = (re.findall(r"(\d+) seats", g) or [""])[0]
        self.used: set[int] = set()
        self.quoted_i = 0

    def _value_for(self, label: str) -> str | None:
        lab = label.lower()
        if "email" in lab:
            return self.email or None
        if "zip" in lab:
            return self.zip or None
        if "name" in lab and self.names:
            return self.names[0]
        if "address" in lab or "street" in lab:
            return self.addr or None
        if "seat" in lab:
            return self.seats or None
        if self.quoted_i < len(self.quoted):
            self.quoted_i += 1
            return self.quoted[self.quoted_i - 1]
        return None

    @staticmethod
    def _mentioned(label: str, goal_lower: str) -> bool:
        """True if most content words (len > 3) of a label appear in the goal, e.g. 'I accept the terms'."""
        words = [w for w in re.findall(r"[a-z]+", label.lower()) if len(w) > 3]
        if not words:
            return label.lower() in re.findall(r"[a-z]+", goal_lower)
        return sum(w in goal_lower for w in words) / len(words) >= 0.5

    def act(self, obs, info):
        nodes = parse_axtree(obs["axtree"])
        gl = self.goal.lower()
        for n in nodes:
            if n["bid"] in self.used:
                continue
            if n["role"] == "textbox" and 'value=""' in n["line"]:
                self.used.add(n["bid"])
                v = self._value_for(n["name"])
                if v:
                    return f"type({n['bid']}, {v!r})"
            if n["role"] in ("checkbox", "radio") and "unchecked" in n["line"] and self._mentioned(n["name"], gl):
                self.used.add(n["bid"])
                return f"click({n['bid']})"
            if n["role"] == "combobox":
                self.used.add(n["bid"])
                opts = re.findall(r'"([^"]*)"', n["line"].split("options=", 1)[-1])
                hit = next((o for o in opts if o.lower() in gl), None)
                if hit:
                    return f"select({n['bid']}, {hit!r})"
        # buttons whose label quotes something in the goal (e.g. "Mark done Pay rent")
        for n in nodes:
            if n["role"] == "button" and n["bid"] not in self.used and any(q in n["name"] for q in self.quoted):
                self.used.add(n["bid"])
                return f"click({n['bid']})"
        for n in nodes:
            if n["role"] == "button" and FORWARD.match(n["name"]) and n["bid"] not in self.used:
                self.used.add(n["bid"])
                return f"click({n['bid']})"
        return "scroll(450)"

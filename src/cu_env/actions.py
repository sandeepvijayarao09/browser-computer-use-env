"""Text action language for the environment.

Actions are short function-call strings, the same format an LLM agent emits:

    click(12)              click the element with bid 12 (must be inside the viewport)
    click_xy(320, 200)     click viewport pixel coordinates (for screenshot-only agents)
    type(7, "hello")       clear the textbox with bid 7 and type text
    select(9, "Express")   choose an option of the <select> with bid 9 by its visible text
    scroll(400)            scroll the page vertically by N pixels (negative = up)
    press("Enter")         press a keyboard key on the focused element
    noop()                 do nothing
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

ACTION_NAMES = ("click", "click_xy", "type", "select", "scroll", "press", "noop")
_ALLOWED_KEYS = {"Enter", "Tab", "Escape", "Backspace", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"}
_CALL = re.compile(r"^\s*([a-z_]+)\s*\((.*)\)\s*$", re.S)


class ActionError(ValueError):
    pass


@dataclass(frozen=True)
class Action:
    name: str
    args: tuple

    def __str__(self) -> str:
        return f"{self.name}({', '.join(repr(a) if isinstance(a, str) else str(a) for a in self.args)})"


def parse_action(text: str) -> Action:
    m = _CALL.match(text or "")
    if not m:
        raise ActionError(f"not an action call: {text!r}")
    name, raw = m.group(1), m.group(2).strip()
    if name not in ACTION_NAMES:
        raise ActionError(f"unknown action {name!r}")
    try:
        args: tuple = tuple(ast.literal_eval(f"({raw},)")) if raw else tuple()
    except (SyntaxError, ValueError) as e:
        raise ActionError(f"bad arguments in {text!r}: {e}") from None
    sig = {
        "click": (int,),
        "click_xy": (int, int),
        "type": (int, str),
        "select": (int, str),
        "scroll": (int,),
        "press": (str,),
        "noop": (),
    }[name]
    if len(args) != len(sig) or not all(isinstance(a, t) and not isinstance(a, bool) for a, t in zip(args, sig)):
        raise ActionError(f"{name} expects {tuple(t.__name__ for t in sig)}, got {args!r}")
    if name == "press" and args[0] not in _ALLOWED_KEYS:
        raise ActionError(f"key {args[0]!r} not allowed")
    if name == "type" and len(args[1]) > 500:
        raise ActionError("text too long")
    return Action(name, tuple(args))

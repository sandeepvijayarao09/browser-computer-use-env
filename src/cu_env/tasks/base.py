"""Task interface: seeded parameters, a local web page, a goal, a sparse success check and a reference plan."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

PAGE_CSS = """
* { box-sizing: border-box; animation: none !important; transition: none !important; caret-color: transparent; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 14px; margin: 16px; color: #222; background: #fff; }
button { font: inherit; padding: 4px 10px; margin: 2px; cursor: pointer; }
input, select, textarea { font: inherit; padding: 3px 6px; margin: 2px 0 8px; }
label { display: block; }
table { border-collapse: collapse; } td, th { border: 1px solid #ccc; padding: 3px 8px; }
.card { border: 1px solid #ccc; border-radius: 6px; padding: 8px 12px; margin: 6px 0; }
.muted { color: #666; } .done { text-decoration: line-through; }
"""

PAGE_JS = """
window.submitTask = function (payload) {
  window.__submitted = true;
  window.__submit(JSON.stringify(payload));
  document.body.innerHTML = '<h1>Submitted</h1><p>Thank you.</p>';
};
"""


def page(title: str, body: str, data: dict, script: str) -> str:
    """Render a self-contained task page. `data` is injected as window.DATA."""
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title><style>{PAGE_CSS}</style></head><body>{body}"
        f"<script>window.DATA = {json.dumps(data)};{PAGE_JS}\n{script}</script></body></html>"
    )


@dataclass(frozen=True)
class Step:
    """One intent of a reference plan, resolved against the live accessibility tree.

    op: click | type | select | press | scroll. `name` must match an element's accessible name exactly.
    """
    op: str
    role: str = ""
    name: str = ""
    text: str = ""
    amount: int = 0


@dataclass
class Task:
    name: str = ""
    max_steps: int = 40
    description: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def sample_params(self, rng: random.Random) -> dict:
        raise NotImplementedError

    def goal(self, p: dict) -> str:
        raise NotImplementedError

    def html(self, p: dict) -> str:
        raise NotImplementedError

    def check(self, p: dict, pl: dict) -> bool:
        raise NotImplementedError

    def reference(self, p: dict) -> list[Step]:
        raise NotImplementedError

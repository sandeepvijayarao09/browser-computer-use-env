"""Gymnasium environment over a sandboxed headless Chromium (Playwright).

Observation (Dict):
    screenshot  uint8 [H, W, 3] viewport pixels
    axtree      text accessibility tree of elements inside the viewport, one `[bid] role "name" ...` per line
    goal        natural-language instruction for this episode
Action: a text call such as `click(12)` or `type(7, "hi")` (see cu_env.actions).
Reward: sparse. 1.0 on the step where the page submits a payload that passes the task's Python check, else 0.0.
The first submission ends the episode (terminated=True) whether it is right or wrong, so guessing is not free.
Episodes are truncated at the task's max_steps.

Sandbox: every request is intercepted; only the in-memory task page at http://task.local/ is served and all other
network requests are aborted and counted in info["blocked_requests"]. Each reset gets a fresh browser context
(no cookies/storage carry over), Math.random and Date are seeded/frozen, and CSS animations are disabled, so the
same seed and action sequence reproduce the same observations byte for byte.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import string
import sys
from importlib import resources
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from .actions import Action, ActionError, parse_action
from .tasks import TASKS, Task

TASK_URL = "http://task.local/index.html"
PRINTABLE = frozenset(string.printable)
_OBSERVE_JS = resources.files("cu_env").joinpath("observe.js").read_text()
_BID_LINE = re.compile(r"^\s*\[(\d+)\] (\S+)(?: \"([^\"]*)\")?")

_INIT_JS = """
(() => {
  let s = %d >>> 0;
  Math.random = function () { s = (s + 0x6D2B79F5) >>> 0; let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const fixed = 1767225600000; const _D = Date;
  Date = class extends _D { constructor(...a) { super(...(a.length ? a : [fixed])); } static now() { return fixed; } };
})();
"""


_PW_DRIVER = None
_PW_PID: int | None = None


def _playwright():
    """One Playwright driver per process; each env launches its own browser from it.

    The driver is keyed by PID. Under the 'fork' start method (the Linux default, used by
    gym.vector.AsyncVectorEnv and ProcessPoolExecutor) a child inherits the parent's module
    globals, including a driver whose pipe and event loop belong to the parent. Launching a
    browser through that inherited handle fails with TargetClosedError, so a forked child
    must start its own driver (and must not stop the parent's at exit).
    """
    global _PW_DRIVER, _PW_PID
    pid = os.getpid()
    if _PW_DRIVER is None or _PW_PID != pid:
        import atexit
        _PW_DRIVER = sync_playwright().start()
        _PW_PID = pid
        atexit.register(_stop_driver, _PW_DRIVER, pid)
    return _PW_DRIVER


def _stop_driver(driver, pid: int) -> None:
    if os.getpid() == pid:  # never tear down a driver from a process that did not start it
        try:
            driver.stop()
        except Exception:  # noqa: BLE001 - best effort at interpreter exit
            pass


def _launch_args() -> list[str]:
    args = ["--disable-extensions", "--disable-background-networking", "--disable-sync",
            "--no-first-run", "--disable-gpu", "--font-render-hinting=none",
            # Grayscale text antialiasing only. With LCD (subpixel) text, as on Linux/X11-style font configs,
            # a glyph's colour fringe can spill one pixel past the text's paint rect; whether that pixel survives
            # depends on which partial re-raster happened to cover it, so the same page state could hash differently
            # on a slow runner. Grayscale glyphs stay inside their bounds.
            "--disable-lcd-text"]
    if sys.platform.startswith("linux"):
        # Containers and CI runners: small /dev/shm and no user namespaces for the sandbox.
        args.append("--disable-dev-shm-usage")
        if os.environ.get("CI") or os.environ.get("CU_ENV_NO_SANDBOX") or os.geteuid() == 0:
            args.append("--no-sandbox")
    return args


def parse_axtree(tree: str) -> list[dict]:
    """Parse axtree text into [{bid, role, name, line}] (used by agents and the validator)."""
    out = []
    for line in tree.splitlines():
        m = _BID_LINE.match(line)
        if m:
            out.append({"bid": int(m.group(1)), "role": m.group(2), "name": m.group(3) or "", "line": line.strip()})
    return out


class BrowserEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 2}

    def __init__(self, task: str | Task = "login", viewport: tuple[int, int] = (800, 600), headless: bool = True,
                 render_mode: str | None = "rgb_array", max_steps: int | None = None):
        self.task: Task = TASKS[task] if isinstance(task, str) else task
        self.viewport = viewport
        self.headless = headless
        self.render_mode = render_mode
        self.max_steps = max_steps or self.task.max_steps
        w, h = viewport
        self.observation_space = spaces.Dict({
            "screenshot": spaces.Box(0, 255, (h, w, 3), np.uint8),
            "axtree": spaces.Text(max_length=50_000, charset=PRINTABLE),
            "goal": spaces.Text(max_length=1_000, charset=PRINTABLE),
        })
        self.action_space = spaces.Text(max_length=600, charset=PRINTABLE)
        self._pw = self._browser = self._context = self.page = None
        self.params: dict = {}
        self.seed_value: int | None = None
        self._visible_bids: set[int] = set()
        self._last_obs: dict | None = None

    # ------------------------------------------------------------------ browser plumbing
    def _ensure_browser(self):
        if self._browser is None:
            self._pw = _playwright()
            self._browser = self._pw.chromium.launch(headless=self.headless, args=_launch_args())

    def _route(self, route):
        if route.request.url.startswith("http://task.local/"):
            route.fulfill(status=200, content_type="text/html; charset=utf-8", body=self._html)
        else:
            self.blocked_requests += 1
            route.abort()

    def _on_submit(self, _source, payload: str):
        if self.submission is None:  # only the first submission counts
            try:
                self.submission = json.loads(payload)
            except (TypeError, ValueError):
                self.submission = {"_invalid": True}

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**31 - 1))
        self.seed_value = seed
        self.params = self.task.sample_params(random.Random(seed))
        self._html = self.task.html(self.params)
        self.submission: dict | None = None
        self.steps = 0
        self.blocked_requests = 0
        self._ensure_browser()
        if self._context is not None:
            self._context.close()
        self._context = self._browser.new_context(
            viewport={"width": self.viewport[0], "height": self.viewport[1]}, device_scale_factor=1,
            locale="en-US", timezone_id="UTC", service_workers="block", accept_downloads=False)
        self._context.add_init_script(_INIT_JS % seed)
        self._context.route("**/*", self._route)
        self.page = self._context.new_page()
        self._context.on("page", lambda p: p.close() if p != self.page else None)  # no popups
        self.page.on("dialog", lambda d: d.dismiss())
        self.page.expose_binding("__submit", self._on_submit)
        self.page.goto(TASK_URL, wait_until="load")
        obs = self._observe()
        return obs, self._info(None)

    def step(self, action: str | Action):
        if self.page is None:
            raise RuntimeError("call reset() first")
        self.steps += 1
        error = None
        try:
            a = action if isinstance(action, Action) else parse_action(str(action))
            self._execute(a)
        except ActionError as e:
            error = str(e)
        except PlaywrightError as e:
            error = "browser: " + str(e).splitlines()[0][:200]
        self._flush()
        terminated = self.submission is not None
        success = bool(terminated and self.task.check(self.params, self.submission))
        reward = 1.0 if success else 0.0
        truncated = (not terminated) and self.steps >= self.max_steps
        obs = self._observe()
        return obs, reward, terminated, truncated, self._info(error, success)

    def render(self):
        return None if self._last_obs is None else self._last_obs["screenshot"]

    def close(self):
        for obj in (self._context, self._browser):
            try:
                if obj is not None:
                    obj.close()
            except PlaywrightError:
                pass
        self._pw = self._browser = self._context = self.page = None

    # ------------------------------------------------------------------ internals
    def _execute(self, a: Action):
        page = self.page
        if a.name == "noop":
            return
        if a.name == "scroll":
            page.evaluate("dy => window.scrollBy(0, dy)", a.args[0])
            return
        if a.name == "press":
            page.keyboard.press(a.args[0])
            return
        if a.name == "click_xy":
            x, y = a.args
            if not (0 <= x < self.viewport[0] and 0 <= y < self.viewport[1]):
                raise ActionError("coordinates outside the viewport")
            page.mouse.click(x, y)
            return
        bid = a.args[0]
        if bid not in self._visible_bids:
            raise ActionError(f"element {bid} is not in the current view")
        loc = page.locator(f'[data-bid="{bid}"]')
        if a.name == "click":
            loc.click(timeout=1500)
        elif a.name == "type":
            loc.fill(a.args[1], timeout=1500)
        elif a.name == "select":
            loc.select_option(label=a.args[1], timeout=1500)

    def _flush(self):
        """Let page handlers and the submit binding run to completion before observing."""
        for _ in range(20):
            try:
                pending = self.page.evaluate(
                    "() => new Promise(r => requestAnimationFrame(() => setTimeout(() => r(!!window.__submitted), 0)))")
            except PlaywrightError:
                return
            if not pending or self.submission is not None:
                return
            self.page.wait_for_timeout(5)

    def _observe(self) -> dict:
        res = self.page.evaluate(_OBSERVE_JS)
        tree = f"# scroll y={res['scrollY']} of {res['maxScrollY']}\n" + res["tree"]
        self._visible_bids = {n["bid"] for n in parse_axtree(res["tree"])}
        png = self.page.screenshot(type="png", animations="disabled", caret="hide")
        shot = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.uint8)
        self._last_obs = {"screenshot": shot, "axtree": tree, "goal": self.task.goal(self.params)}
        return self._last_obs

    def _info(self, error: str | None, success: bool = False) -> dict:
        return {"task": self.task.name, "seed": self.seed_value, "step": self.steps, "action_error": error,
                "submission": self.submission, "success": success, "blocked_requests": self.blocked_requests}


def obs_digest(obs: dict) -> str:
    """Stable hash of an observation (pixels + accessibility tree) for determinism checks."""
    h = hashlib.sha256()
    h.update(obs["screenshot"].tobytes())
    h.update(obs["axtree"].encode())
    return h.hexdigest()

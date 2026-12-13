"""Browser-backed tests (headless Chromium via Playwright)."""
import multiprocessing as mp

import gymnasium as gym
import numpy as np
import pytest

import cu_env  # noqa: F401  (registers CuEnv/*-v0)
from cu_env import BrowserEnv, TASKS, parse_axtree
from cu_env.agents import FillEverythingAgent, ReferenceAgent, SubmitFirstAgent
from cu_env.llm_agent import LLMAgent, ScriptedBackend
from cu_env.rollout import run_episode


@pytest.fixture(scope="module")
def env():
    e = BrowserEnv("login")
    yield e
    e.close()


def use(env, name):
    env.task = TASKS[name]
    env.max_steps = env.task.max_steps
    return env


def test_spaces_and_observation(env):
    obs, info = use(env, "login").reset(seed=0)
    assert obs["screenshot"].shape == (600, 800, 3) and obs["screenshot"].dtype == np.uint8
    assert env.observation_space["screenshot"].contains(obs["screenshot"])
    assert "Sign in" in obs["axtree"] and obs["goal"]
    assert info["blocked_requests"] == 0


@pytest.mark.parametrize("name", list(TASKS))
def test_reference_solves_every_task(env, name):
    ep = run_episode(use(env, name), ReferenceAgent(), seed=11)
    assert ep["success"] and ep["return"] == 1.0 and ep["terminated"]
    assert ep["rewards"][:-1] == [0.0] * (len(ep["rewards"]) - 1)  # sparse: only the last step pays


def test_determinism_same_seed_same_trajectory(env):
    a = run_episode(use(env, "todo"), ReferenceAgent(), seed=5)
    b = run_episode(env, ReferenceAgent(), seed=5)
    assert a["digests"] == b["digests"]


def test_text_is_grayscale_antialiased(env):
    # LCD (subpixel) text leaves coloured fringes that can spill past a glyph's paint rect and survive or not
    # depending on partial re-raster timing, which broke replay determinism on CI. The checkout page is all
    # grays, so with grayscale text antialiasing no pixel should carry colour.
    obs, _ = use(env, "checkout").reset(seed=0)
    px = obs["screenshot"].astype(int)
    assert int(((px.max(-1) - px.min(-1)) > 20).sum()) == 0


def test_wrong_submission_terminates_with_zero(env):
    ep = run_episode(use(env, "login"), SubmitFirstAgent(), seed=0)
    assert ep["terminated"] and not ep["success"] and ep["return"] == 0.0


@pytest.mark.parametrize("name", ["checkout", "wizard", "todo"])
def test_fill_everything_probe_gets_nothing(env, name):
    ep = run_episode(use(env, name), FillEverythingAgent(), seed=0)
    assert not ep["success"]


def test_offscreen_elements_need_scrolling(env):
    obs, _ = use(env, "scroll_find").reset(seed=0)
    assert "Confirm selection" not in obs["axtree"]
    target = env.params["target"]
    assert f"Select SKU {target}" not in obs["axtree"]
    # clicking a bid that is not on screen is rejected
    _, _, _, _, info = env.step("click(9999)")
    assert "not in the current view" in info["action_error"]


def test_invalid_action_is_a_noop_step(env):
    use(env, "login").reset(seed=0)
    _, r, term, trunc, info = env.step("launch_missiles()")
    assert r == 0 and not term and info["action_error"]


def test_truncation_at_max_steps(env):
    use(env, "login").reset(seed=0)
    env.max_steps = 3
    for _ in range(3):
        _, _, term, trunc, _ = env.step("noop()")
    assert trunc and not term


def test_external_network_is_blocked(env):
    use(env, "login").reset(seed=0)
    env.page.evaluate("() => fetch('https://example.com/').catch(() => 0)")
    env.step("noop()")
    assert env.blocked_requests >= 1


def test_llm_agent_loop_with_scripted_backend(env):
    use(env, "login").reset(seed=0)
    nodes = parse_axtree(env._last_obs["axtree"])
    bid = {n["name"]: n["bid"] for n in nodes if n["role"] in ("textbox", "button")}
    p = env.params
    replies = [f'type({bid["Username"]}, "{p["target"]}")', f'Next: type({bid["Password"]}, "{p["creds"][p["target"]]}")',
               f'click({bid["Sign in"]})']
    ep = run_episode(env, LLMAgent(ScriptedBackend(replies)), seed=0)
    assert ep["success"]


def test_gym_make():
    e = gym.make("CuEnv/wizard-v0")
    obs, _ = e.reset(seed=1)
    assert "Full name" in obs["axtree"]
    e.close()


def _mk_login():
    return gym.make("CuEnv/login-v0")


def _mk_todo():
    return gym.make("CuEnv/todo-v0")


# "fork" is the Linux default start method and the one CI exercises. It used to fail with
# TargetClosedError because the children inherited the parent's Playwright driver; the
# `env` fixture above has already started that driver in this process, so this reproduces it.
_CONTEXTS = [None, "spawn"] + (["fork"] if "fork" in mp.get_all_start_methods() else [])


@pytest.mark.parametrize("context", _CONTEXTS)
def test_async_vector_env(env, context):
    use(env, "login").reset(seed=0)  # make sure this (parent) process holds a live driver + browser
    venv = gym.vector.AsyncVectorEnv([_mk_login, _mk_todo], context=context)
    obs, _ = venv.reset(seed=[0, 1])
    assert obs["screenshot"].shape == (2, 600, 800, 3)
    _, r, term, trunc, _ = venv.step(("noop()", "scroll(100)"))
    assert list(r) == [0.0, 0.0] and not any(term)
    venv.close()

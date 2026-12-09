import random

import pytest

from cu_env import ActionError, parse_action
from cu_env.llm_agent import extract_action
from cu_env.stats import wilson
from cu_env.tasks import TASKS


def test_parse_valid_actions():
    assert parse_action("click(3)").args == (3,)
    assert parse_action('type(7, "a, b")').args == (7, "a, b")
    assert parse_action("scroll(-450)").args == (-450,)
    assert parse_action('press("Enter")').name == "press"
    assert parse_action("noop()").args == ()


@pytest.mark.parametrize("bad", ["click", "click('x')", "rm(1)", "type(1)", 'press("F12")', "click(True)",
                                 "__import__('os')", "click(1); noop()"])
def test_parse_rejects(bad):
    with pytest.raises(ActionError):
        parse_action(bad)


def test_extract_action_from_chatty_reply():
    assert extract_action("Sure.\n`click(12)`") == "click(12)"
    assert extract_action('I will type(3, "x")') == 'type(3, "x")'
    assert extract_action("no idea") is None


def test_wilson_bounds():
    lo, hi = wilson(0, 10)
    assert lo == 0 and 0.2 < hi < 0.35
    lo, hi = wilson(10, 10)
    assert hi == 1 and 0.65 < lo < 0.8


@pytest.mark.parametrize("name", list(TASKS))
def test_params_are_seeded(name):
    t = TASKS[name]
    assert t.sample_params(random.Random(3)) == t.sample_params(random.Random(3))
    assert t.sample_params(random.Random(3)) != t.sample_params(random.Random(4))


@pytest.mark.parametrize("name", list(TASKS))
def test_check_rejects_empty_payload(name):
    t = TASKS[name]
    p = t.sample_params(random.Random(0))
    assert not t.check(p, {})

"""cu_env: a computer-use RL environment over a sandboxed headless browser."""
from gymnasium.envs.registration import register

from .actions import Action, ActionError, parse_action
from .env import BrowserEnv, obs_digest, parse_axtree
from .tasks import TASKS

for _name in TASKS:
    register(id=f"CuEnv/{_name}-v0", entry_point="cu_env.env:BrowserEnv", kwargs={"task": _name})

__all__ = ["Action", "ActionError", "BrowserEnv", "TASKS", "obs_digest", "parse_action", "parse_axtree"]
__version__ = "0.1.0"

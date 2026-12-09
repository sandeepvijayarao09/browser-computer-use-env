"""Episode rollout shared by the validator, baselines and tests."""
from __future__ import annotations

from .env import BrowserEnv, obs_digest


def run_episode(env: BrowserEnv, agent, seed: int, record: bool = True, keep_trace: bool = False) -> dict:
    obs, info = env.reset(seed=seed)
    agent.reset(env)
    digests = [obs_digest(obs)] if record else []
    actions, errors, rewards, trace = [], [], [], []
    terminated = truncated = False
    while not (terminated or truncated):
        a = agent.act(obs, info)
        if keep_trace:
            trace.append({"axtree": obs["axtree"], "action": a})
        obs, r, terminated, truncated, info = env.step(a)
        actions.append(a)
        rewards.append(r)
        if info["action_error"]:
            errors.append(f"step {info['step']}: {a} -> {info['action_error']}")
        if record:
            digests.append(obs_digest(obs))
    return {"task": env.task.name, "seed": seed, "success": bool(info["success"]), "return": float(sum(rewards)),
            "steps": len(actions), "terminated": terminated, "truncated": truncated, "actions": actions,
            "rewards": rewards, "errors": errors, "digests": digests, "submission": info["submission"],
            "blocked_requests": info["blocked_requests"], "last_axtree": obs["axtree"], "trace": trace}

"""Baseline runs: success rate per task with Wilson 95% intervals, plus failure-mode examples."""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

from .agents import RandomAgent, ReferenceAgent, ScriptedAgent
from .env import BrowserEnv
from .rollout import run_episode
from .stats import wilson
from .tasks import TASKS

AGENTS = ("reference", "scripted", "random", "llm")


def make_agent(kind: str, seed: int = 0, model: str = "haiku"):
    if kind == "reference":
        return ReferenceAgent()
    if kind == "scripted":
        return ScriptedAgent()
    if kind == "random":
        return RandomAgent(seed=seed)
    if kind == "llm":
        from .llm_agent import ClaudeCLIBackend, LLMAgent
        return LLMAgent(ClaudeCLIBackend(model=model))
    raise ValueError(kind)


def run_task(args) -> dict:
    task, kind, seeds, model = args
    env = BrowserEnv(task)
    eps, cost, calls = [], 0.0, 0
    llm_issues = {"timeouts": 0, "errors": 0, "unparsed_replies": 0}
    try:
        for s in seeds:
            agent = make_agent(kind, seed=s, model=model)
            ep = run_episode(env, agent, seed=s, record=False)
            if kind == "llm":
                cost += agent.backend.cost_usd
                calls += agent.backend.calls
                llm_issues["timeouts"] += agent.backend.timeouts
                llm_issues["errors"] += agent.backend.errors
                llm_issues["unparsed_replies"] += agent.unparsed
            eps.append(ep)
    finally:
        env.close()
    k = sum(e["success"] for e in eps)
    fails = [{"seed": e["seed"], "steps": e["steps"], "truncated": e["truncated"], "last_actions": e["actions"][-5:],
              "errors": e["errors"][-3:], "submission": e["submission"]} for e in eps if not e["success"]]
    return {"task": task, "agent": kind, "episodes": len(eps), "successes": k, "rate": k / len(eps),
            "ci95": wilson(k, len(eps)), "mean_steps": sum(e["steps"] for e in eps) / len(eps),
            "llm_calls": calls, "llm_cost_usd": round(cost, 4), "llm_issues": llm_issues, "failures": fails}


def run_baseline(kind: str, tasks: list[str] | None = None, seeds: int = 5, seed_offset: int = 5000,
                 workers: int = 4, model: str = "haiku") -> dict:
    tasks = tasks or list(TASKS)
    jobs = [(t, kind, list(range(seed_offset, seed_offset + seeds)), model) for t in tasks]
    t0 = time.time()
    if workers <= 1:
        per = [run_task(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            per = list(ex.map(run_task, jobs))
    k = sum(r["successes"] for r in per)
    n = sum(r["episodes"] for r in per)
    return {"agent": kind, "model": model if kind == "llm" else None, "tasks": per, "successes": k, "episodes": n,
            "rate": k / n, "ci95": wilson(k, n), "llm_cost_usd": round(sum(r["llm_cost_usd"] for r in per), 4),
            "llm_calls": sum(r["llm_calls"] for r in per), "wall_seconds": round(time.time() - t0, 1),
            "seeds": f"{seed_offset}..{seed_offset + seeds - 1}"}


def format_baselines(results: list[dict]) -> str:
    tasks = [r["task"] for r in results[0]["tasks"]]
    head = "| task | " + " | ".join(r["agent"] + (f" ({r['model']})" if r["model"] else "") for r in results) + " |"
    lines = [head, "|---|" + "---|" * len(results)]
    for i, t in enumerate(tasks):
        cells = []
        for r in results:
            x = r["tasks"][i]
            cells.append(f"{x['successes']}/{x['episodes']}")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("| **overall** | " + " | ".join(
        f"**{r['successes']}/{r['episodes']} = {r['rate']:.0%}** (95% CI {r['ci95'][0]:.0%}-{r['ci95'][1]:.0%})"
        for r in results) + " |")
    return "\n".join(lines)

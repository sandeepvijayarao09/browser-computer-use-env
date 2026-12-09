"""Command line: cu-env {tasks,validate,baseline,demo}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cu-env", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tasks", help="list tasks")

    v = sub.add_parser("validate", help="solvability / determinism / reward-hacking checks (non-zero exit on failure)")
    v.add_argument("--tasks", nargs="*")
    v.add_argument("--seeds", type=int, default=5)
    v.add_argument("--random-episodes", type=int, default=10)
    v.add_argument("--random-max-steps", type=int, default=25)
    v.add_argument("--workers", type=int, default=4)
    v.add_argument("--out", default="results/validation.json")

    b = sub.add_parser("baseline", help="success rates with 95%% CIs")
    b.add_argument("agent", choices=["reference", "scripted", "random", "llm"])
    b.add_argument("--tasks", nargs="*")
    b.add_argument("--seeds", type=int, default=5)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--model", default="haiku")
    b.add_argument("--out", default=None)

    d = sub.add_parser("demo", help="run one reference episode and save the screenshots")
    d.add_argument("--task", default="checkout")
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", default="results/demo")

    a = ap.parse_args(argv)
    if a.cmd == "tasks":
        from .tasks import TASKS
        for t in TASKS.values():
            print(f"{t.name:14s} max_steps={t.max_steps:3d}  {t.description}")
        return 0
    if a.cmd == "validate":
        from .validate import format_report, validate
        rep = validate(a.tasks, workers=a.workers, seeds=a.seeds, random_episodes=a.random_episodes,
                       random_max_steps=a.random_max_steps)
        _save(a.out, rep)
        print(format_report(rep))
        return 0 if rep["ok"] else 1
    if a.cmd == "baseline":
        from .baselines import format_baselines, run_baseline
        rep = run_baseline(a.agent, a.tasks, seeds=a.seeds, workers=a.workers, model=a.model)
        _save(a.out or f"results/baseline_{a.agent}.json", rep)
        print(format_baselines([rep]))
        if a.agent == "llm":
            print(f"LLM calls {rep['llm_calls']}, cost ${rep['llm_cost_usd']}")
        return 0
    if a.cmd == "demo":
        from PIL import Image

        from .agents import ReferenceAgent
        from .env import BrowserEnv
        env = BrowserEnv(a.task)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        obs, info = env.reset(seed=a.seed)
        agent = ReferenceAgent()
        agent.reset(env)
        print("GOAL:", obs["goal"])
        Image.fromarray(obs["screenshot"]).save(out / f"{a.task}_00.png")
        done, i, ret = False, 0, 0.0
        while not done:
            act = agent.act(obs, info)
            obs, r, term, trunc, info = env.step(act)
            i += 1
            ret += r
            Image.fromarray(obs["screenshot"]).save(out / f"{a.task}_{i:02d}.png")
            print(f"step {i:2d}: {act:45s} reward={r}")
            done = term or trunc
        env.close()
        print(f"return={ret} success={info['success']} steps={i} screenshots in {out}/")
        return 0 if info["success"] else 1
    return 2


def _save(path: str, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())

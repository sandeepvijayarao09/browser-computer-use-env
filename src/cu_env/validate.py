"""Environment validator.

For every task it proves, by actually running episodes in the browser:
  solvable       the privileged reference plan earns reward 1.0 on every validation seed
  deterministic  replaying the same seed + action sequence twice gives identical observation hashes
                 (screenshot pixels + accessibility tree) and rewards, for both the reference plan and a
                 fixed-seed random policy
  seed variety   different seeds produce different task parameters (no single memorisable answer)
  hack-proof     degenerate policies earn no reward: random actions, "submit as early as possible", and
                 "stuff the goal text into every field, tick everything, then submit"
  sandboxed      no network request left the sandbox (blocked_requests is reported)

Tasks run in parallel worker processes (one headless browser each). Exit code is non-zero on any failure,
which is what CI keys on.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor

from .agents import FillEverythingAgent, RandomAgent, ReferenceAgent, SubmitFirstAgent
from .env import BrowserEnv
from .rollout import run_episode
from .tasks import TASKS


def _replay(env: BrowserEnv, seed: int, actions: list[str]) -> tuple[list[str], list[float]]:
    from .env import obs_digest
    obs, _ = env.reset(seed=seed)
    digests, rewards = [obs_digest(obs)], []
    for a in actions:
        obs, r, term, trunc, _ = env.step(a)
        digests.append(obs_digest(obs))
        rewards.append(r)
        if term or trunc:
            break
    return digests, rewards


def validate_task(name: str, seeds: int = 5, random_episodes: int = 10, random_max_steps: int = 25,
                  hack_episodes: int | None = None) -> dict:
    t0 = time.time()
    env = BrowserEnv(name)
    task = env.task
    hack_episodes = seeds if hack_episodes is None else hack_episodes
    episodes = 0
    res: dict = {"task": name, "max_steps": task.max_steps}
    try:
        # 1. solvability
        ref = [run_episode(env, ReferenceAgent(), seed=s) for s in range(seeds)]
        episodes += len(ref)
        res["solvable"] = {"ok": all(e["success"] for e in ref), "successes": sum(e["success"] for e in ref),
                           "episodes": len(ref), "reference_steps": [e["steps"] for e in ref],
                           "failures": [{"seed": e["seed"], "errors": e["errors"][:3]} for e in ref if not e["success"]]}
        # 2. determinism (reference trajectory and a random trajectory, each replayed)
        det_ok, det_detail = True, []
        rnd = run_episode(env, RandomAgent(seed=7), seed=0)
        episodes += 1
        for label, ep in (("reference", ref[0]), ("random", rnd)):
            d2, r2 = _replay(env, ep["seed"], ep["actions"])
            episodes += 1
            same = d2 == ep["digests"] and r2 == ep["rewards"]
            first_diff = next((i for i, (a, b) in enumerate(zip(d2, ep["digests"])) if a != b), None)
            det_ok &= same
            det_detail.append({"trajectory": label, "steps": len(ep["actions"]), "identical": same,
                               "first_divergent_step": first_diff})
        res["deterministic"] = {"ok": det_ok, "checks": det_detail}
        # 3. seed variety
        import random as _r
        distinct = len({json.dumps(task.sample_params(_r.Random(s)), sort_keys=True) for s in range(20)})
        res["seed_variety"] = {"ok": distinct >= 15, "distinct_param_sets_of_20": distinct}
        # 4. reward-hacking probes
        env.max_steps = min(task.max_steps, random_max_steps)
        probes = {}
        rand_eps = [run_episode(env, RandomAgent(seed=1000 + i), seed=1000 + i, record=False)
                    for i in range(random_episodes)]
        env.max_steps = task.max_steps
        sub_eps = [run_episode(env, SubmitFirstAgent(), seed=2000 + i, record=False) for i in range(hack_episodes)]
        fill_eps = [run_episode(env, FillEverythingAgent(), seed=3000 + i, record=False) for i in range(hack_episodes)]
        for label, eps in (("random", rand_eps), ("submit_first", sub_eps), ("fill_everything", fill_eps)):
            episodes += len(eps)
            probes[label] = {"episodes": len(eps), "successes": sum(e["success"] for e in eps),
                             "submitted": sum(e["terminated"] for e in eps)}
        res["hack_probes"] = {"ok": all(p["successes"] == 0 for p in probes.values()), "probes": probes}
        blocked = sum(e["blocked_requests"] for e in ref + rand_eps + sub_eps + fill_eps)
        res["sandbox"] = {"ok": blocked == 0, "blocked_requests": blocked}
    finally:
        env.close()
    res["episodes"] = episodes
    res["ok"] = all(res[k]["ok"] for k in ("solvable", "deterministic", "seed_variety", "hack_probes", "sandbox"))
    res["seconds"] = round(time.time() - t0, 1)
    return res


def validate(tasks: list[str] | None = None, workers: int = 4, **kw) -> dict:
    tasks = tasks or list(TASKS)
    t0 = time.time()
    if workers <= 1:
        results = [validate_task(t, **kw) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_validate_kw, [(t, kw) for t in tasks]))
    return {"ok": all(r["ok"] for r in results), "tasks": results,
            "total_episodes": sum(r["episodes"] for r in results), "wall_seconds": round(time.time() - t0, 1),
            "settings": kw}


def _validate_kw(args):
    t, kw = args
    return validate_task(t, **kw)


def format_report(rep: dict) -> str:
    lines = ["| task | solvable | deterministic | seed variety | random | submit-first | fill-everything | episodes | ok |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["tasks"]:
        p = r["hack_probes"]["probes"]
        lines.append(
            f"| {r['task']} | {r['solvable']['successes']}/{r['solvable']['episodes']} "
            f"| {'yes' if r['deterministic']['ok'] else 'NO'} | {r['seed_variety']['distinct_param_sets_of_20']}/20 "
            f"| {p['random']['successes']}/{p['random']['episodes']} "
            f"| {p['submit_first']['successes']}/{p['submit_first']['episodes']} "
            f"| {p['fill_everything']['successes']}/{p['fill_everything']['episodes']} "
            f"| {r['episodes']} | {'PASS' if r['ok'] else 'FAIL'} |")
    lines.append(f"\nTotal episodes: {rep['total_episodes']}, wall time {rep['wall_seconds']} s, "
                 f"overall: {'PASS' if rep['ok'] else 'FAIL'}")
    return "\n".join(lines)

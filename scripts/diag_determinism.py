"""Diagnostic: replay reference/random trajectories N times and report where observations differ."""
import json, os, sys
import numpy as np
from PIL import Image
from cu_env.env import BrowserEnv
from cu_env.agents import ReferenceAgent, RandomAgent
from cu_env.rollout import run_episode
import cu_env.env as _e
if os.environ.get("DIAG_LCD"):  # control: re-enable LCD text
    _orig = _e._launch_args
    _e._launch_args = lambda: [a for a in _orig() if a != "--disable-lcd-text"]

out = sys.argv[1] if len(sys.argv) > 1 else "results/diag"
os.makedirs(out, exist_ok=True)
report = {}
for task in sys.argv[2:] or ["wizard", "checkout", "login"]:
    env = BrowserEnv(task)
    for label, agent in (("reference", ReferenceAgent()), ("random", RandomAgent(seed=7))):
        ep = run_episode(env, agent, seed=0)
        o0, _ = env.reset(seed=0); sh = o0["screenshot"].astype(int)
        print(task, "chromatic pixels at reset:", int(((sh.max(-1) - sh.min(-1)) > 20).sum()), flush=True)
        runs = []
        for rep in range(4):
            obs, _ = env.reset(seed=0)
            seq = [(obs["screenshot"].copy(), obs["axtree"])]
            for a in ep["actions"]:
                obs, r, term, trunc, _ = env.step(a)
                seq.append((obs["screenshot"].copy(), obs["axtree"]))
                if term or trunc:
                    break
            runs.append(seq)
        diffs = []
        base = runs[0]
        for k, seq in enumerate(runs[1:], 1):
            for i, ((s0, t0), (s1, t1)) in enumerate(zip(base, seq)):
                if t0 != t1 or not np.array_equal(s0, s1):
                    d = {"rep": k, "step": i, "action": ep["actions"][i - 1] if i else None, "axtree_same": t0 == t1}
                    if not np.array_equal(s0, s1):
                        m = (s0 != s1).any(-1)
                        ys, xs = np.nonzero(m)
                        d.update(npix=int(m.sum()), bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                                 maxdelta=int(np.abs(s0.astype(int) - s1.astype(int)).max()))
                        if len(diffs) < 3:
                            Image.fromarray(s0).save(f"{out}/{task}_{label}_s{i}_r0.png")
                            Image.fromarray(s1).save(f"{out}/{task}_{label}_s{i}_r{k}.png")
                    if t0 != t1 and len(diffs) < 3:
                        open(f"{out}/{task}_{label}_s{i}_axtree.txt", "w").write(t0 + "\n=====\n" + t1)
                    diffs.append(d)
        report[f"{task}/{label}"] = {"actions": ep["actions"], "diffs": diffs[:20], "ndiffs": len(diffs)}
        print(task, label, len(diffs), diffs[:3], flush=True)
    env.close()
json.dump(report, open(f"{out}/report.json", "w"), indent=1)

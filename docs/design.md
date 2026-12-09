# Design notes

## Goals
1. A computer-use RL environment with the standard Gymnasium API that drives a *real* browser, not a mock DOM.
2. Sparse, programmatically verified rewards on multi-step (long-horizon for their size) web tasks.
3. A validator that proves, by running episodes, that each task is solvable, deterministic, and not
   trivially hackable, and that CI can gate on.
4. Baselines with uncertainty so a number like "LLM agent 60%" comes with its confidence interval.

## Architecture
```
agent ──text action──▶ BrowserEnv.step ──parse_action──▶ Playwright (Chromium, headless)
  ▲                         │                                   │ page JS calls window.__submit(json)
  │                         ▼                                   ▼
  └── obs {screenshot, axtree, goal} ◀── observe.js ◀── DOM     expose_binding ─▶ Task.check(params, payload)
                                                                                     │
                                                                  reward 1.0 / 0.0 ◀─┘ (first submission ends episode)
```
- `tasks/catalog.py`: each task = `sample_params(rng)` (seeded ground truth), `html(params)` (self-contained page),
  `goal(params)`, `check(params, payload)` and `reference(params)` (a plan of role/name intents).
- `env.py`: one browser per env, a fresh context per `reset` (no state carries over), request interception that only
  serves the in-memory page, seeded `Math.random`, frozen `Date`, disabled animations and caret.
- `observe.js`: the accessibility tree is restricted to elements inside the viewport, with ids (`bid`) assigned once
  in DOM order so they are stable across steps and reproducible across runs.
- `validate.py`: per-task checks in parallel worker processes; JSON report + markdown table; exit code for CI.
- `baselines.py`: per-task success with Wilson 95% intervals and failure examples; LLM cost is read from the CLI.

## Decisions (ADR-style)
**ADR-1 Reward from submitted payload, not page text.** The page posts a JSON payload through a Playwright binding
and Python grades it against seeded ground truth. Agents only act through click/type/select/scroll/press, never
JavaScript, so they cannot edit the page's state directly or fake a "Success" banner. Trade-off: each task has to
implement a submit step, which is how real web forms work anyway.

**ADR-2 The first submission ends the episode.** Without this a policy can enumerate answers (submit, read the
outcome, submit again). Wrong submits get 0 and terminate. This is what makes the `submit_first` probe meaningful.

**ADR-3 Viewport-limited accessibility tree.** Including off-screen elements would let agents skip scrolling and
would make the text observation strictly more informative than the screenshot. Clicking an off-screen bid is an
error. `click_xy` exists so screenshot-only agents can use the same environment.

**ADR-4 Determinism by construction, verified by hashing.** Seeded RNG for task params and page JS, frozen clock, no
animations, fixed viewport and device scale factor, a fresh context per episode. The validator hashes
screenshot bytes + axtree for every step of two replays and requires them to be identical. Hashing pixels is
stricter than needed across machines (fonts differ between macOS and Linux CI), so it is checked within a run on
one machine; cross-machine reproducibility is guaranteed at the level of params and rewards.

**ADR-5 Text action language instead of a Dict action space.** `click(12)` / `type(7, "x")` is what LLM agents emit
and is easy to log and replay. The Gymnasium action space is `Text`; invalid strings are a no-op step with
`info["action_error"]`, so a malformed action costs a step but never crashes an episode.

**ADR-6 Processes, not threads, for parallel episodes.** Playwright's sync API is single-threaded per process. The
validator and baselines use a process pool with one browser per worker (`--workers`).

## Long horizon and sparse reward
Reference solutions need 3 to 11 actions (more if the agent scrolls or explores); horizons are 12 to 50 steps and the
only non-zero reward is the terminal one. Tasks need information gathering before acting: reading a password from
a table (login), opening one email to find a code then replying to another (inbox), paging through a 5-page table
with a decoy larger non-pending order (orders_table), scrolling past 15+ off-screen items (scroll_find).

## Scaling past this repo
- More tasks: add a `Task` subclass; the validator picks it up automatically and CI fails until it passes.
- Throughput: ~0.3 s per step on a laptop, dominated by the PNG screenshot; `--workers` scales across cores.
- RL training: the env is a normal Gymnasium env, so it can be vectorised with `gymnasium.vector.AsyncVectorEnv`.
  Training a policy on it is out of scope here (no GPU on the build machine).

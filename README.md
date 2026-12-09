# cu-env: a browser computer-use RL environment with a validation harness

A Gymnasium environment that drives a real headless Chromium through Playwright. Observations are viewport
screenshots plus a text accessibility tree; actions are click / type / select / scroll / key presses; each of the
7 local web tasks has a **sparse reward that Python checks against seeded ground truth**. A validator runs real
episodes to prove every task is **solvable, deterministic and not trivially hackable**, and CI fails on any task
that is not. Baselines report success rates with 95% confidence intervals for a scripted agent, a random agent
and an LLM agent.

![checkout task, step 6](docs/img/checkout_step06.png)

## Quick start
```bash
uv sync --extra dev
uv run playwright install chromium
uv run cu-env tasks                      # list tasks
uv run cu-env demo --task checkout       # one oracle episode, screenshots in results/demo/
uv run cu-env validate --workers 4       # solvability / determinism / reward-hacking report, exit 1 on failure
uv run cu-env baseline scripted --seeds 10
uv run cu-env baseline llm --seeds 3     # needs the Claude Code CLI (`claude`) logged in
uv run pytest -q
```
```python
import gymnasium as gym, cu_env
env = gym.make("CuEnv/inbox-v0")
obs, info = env.reset(seed=0)
print(obs["goal"]); print(obs["axtree"])          # obs["screenshot"] is uint8 [600, 800, 3]
obs, reward, terminated, truncated, info = env.step("click(3)")
```

## Observation, action and reward
| | definition |
|---|---|
| observation | `Dict(screenshot: Box(0,255,(600,800,3),uint8), axtree: Text, goal: Text)`. The axtree lists only elements inside the viewport as `[bid] role "name" value=… checked …`; ids are stable within an episode and reproducible across runs. |
| action | `Text`: `click(bid)`, `click_xy(x, y)`, `type(bid, "text")`, `select(bid, "option")`, `scroll(dy)`, `press("Enter")`, `noop()`. Invalid actions cost a step and return `info["action_error"]`. Clicking an element that is off screen is an error, so the agent must scroll. |
| reward | 1.0 on the step where the page submits a payload that passes the task's check, else 0.0. The **first submission ends the episode** (right or wrong), so answers can't be enumerated. Truncation at the task's `max_steps`. |

### Tasks
Oracle steps = mean actions (including scrolls) the reference plan needed over 10 seeds.

| task | what the agent must do | success check (on the submitted payload) | max steps | oracle steps |
|---|---|---|---|---|
| login | read one user's password from a table of 5, sign in | username and password match the target user | 12 | 3.0 |
| checkout | add 2 products with the right quantities, check out, fill name/address/ZIP, pick shipping | cart dict, all fields and shipping method exact | 40 | 11.4 |
| wizard | 3-page signup: text, radio plan, seats number, annual-billing checkbox (must stay unchecked for monthly), terms | every field exact, terms accepted | 30 | 8.5 |
| inbox | open IT Security's email to read the current code (a decoy expired code exists), reply to the manager with it | reply goes to the manager's email and body is exactly the code | 30 | 6.0 |
| orders_table | page through 30 orders (5 pages) and flag only the highest *pending* order (a larger non-pending decoy exists) | flagged set == {target} | 40 | 3.7 |
| todo | add 2 todos, mark one done, delete one, save | final list (text, done) exact | 40 | 7.0 |
| scroll_find | scroll a 60-item catalog to a target SKU (never on the first screen), select, confirm at the bottom | selected SKU | 50 | 9.0 |

All task parameters (names, prices, codes, targets) come from `random.Random(seed)`; 20 seeds give 20 distinct
parameter sets for every task.

## Validator results (measured; full report in RESULTS.md)
`cu-env validate` runs, per task: 5 reference-plan episodes (solvable), two replays compared hash-by-hash on
screenshot pixels + axtree (deterministic), 20-seed parameter diversity, and three reward-hacking probes: a random
policy, "submit as early as possible", and "stuff the goal text into every field, tick everything, submit".

| task | solvable | deterministic | random | submit-first | fill-everything |
|---|---|---|---|---|---|
| all 7 tasks | 35/35 | 14/14 identical replays | 0/70 | 0/35 | 0/35 |

196 episodes per run, ~200 s on a laptop with 4 workers. Overall PASS.

## Baselines (measured, Wilson 95% CI)
| agent | success |
|---|---|
| reference plan (privileged oracle, proves solvability) | 70/70 = 100% (95-100%) |
| LLM agent, Claude Haiku via `claude -p`, axtree only | **13/21 = 62% (41-79%)**: 3/3 login, checkout, wizard, todo; 1/3 orders_table; 0/3 inbox, scroll_find |
| scripted agent (task-agnostic rules over goal text + axtree) | **5/70 = 7% (3-16%)** |
| random agent | 0/70 = 0% (0-5%) |

Failure examples: the LLM sent the right inbox code as a reply to the wrong email, oscillated between Previous/Next
page on the orders table until the step limit, and scrolled past the target SKU for 50 steps; the scripted agent
can't read the password table and ticks "Annual billing" whenever the goal mentions it, even "leave annual billing
unchecked". Per-task tables and more examples are in [RESULTS.md](RESULTS.md).

## Layout
```
src/cu_env/env.py          Gymnasium env, sandboxed Playwright browser, observation + reward
src/cu_env/observe.js      viewport accessibility tree with stable element ids
src/cu_env/actions.py      text action language and parser
src/cu_env/tasks/          Task interface + the 7 tasks (params, page, goal, check, reference plan)
src/cu_env/agents.py       reference, scripted, random and reward-hacking probe agents
src/cu_env/llm_agent.py    LLM agent with a pluggable backend (Claude Code CLI, scripted for tests)
src/cu_env/validate.py     validator (parallel per-task workers, JSON + markdown report, CI exit code)
src/cu_env/baselines.py    success rates, Wilson intervals, failure examples
docs/design.md             architecture and design decisions (ADRs)
.github/workflows/ci.yml   pytest + validator; the build fails on any unsolvable / non-deterministic / hackable task
```

## Known limitations
- Tasks are small synthetic pages, not real websites; horizons are 12-50 steps, not hundreds.
- Pixel determinism is checked within one machine; font rendering differs between macOS and Linux.
- The LLM baseline uses only the text axtree (no image input) and only 21 episodes, hence the wide interval.
- No RL policy has been trained on the env yet (no GPU on the build machine); it is a standard Gymnasium env and
  works with `gymnasium.vector.AsyncVectorEnv` (tested), so it can plug into an RL library.
- ~0.3 s per step, dominated by the PNG screenshot.

## Safety notes on sandboxing the browser
- Every request is intercepted at the browser-context level: only the in-memory page at `http://task.local/` is
  served, everything else is aborted and counted (`info["blocked_requests"]`). Agents can't browse the internet.
- The agent never runs JavaScript; it only issues the seven actions above. Pages talk to the grader through one
  exposed binding, and only the first payload is graded.
- Fresh browser context per episode (no cookies, storage or service workers carry over), downloads disabled,
  popups closed, dialogs dismissed.
- Chromium still runs with its own process sandbox; this repo does not add OS-level isolation. For untrusted
  agents or real sites, run it inside a container with no network egress.

## License
MIT

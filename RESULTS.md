# Results

All numbers below were measured on an Apple M5 Pro laptop (CPU only, headless Chromium 1255 via Playwright 1.65.2)
on 2026-12-08. Raw outputs: `results/validation.json`, `results/baseline_*.json`.

## Mapping to the project bullets

| bullet | measured |
|---|---|
| Gymnasium computer-use environment over a headless browser with **N** sparse-reward web tasks and screenshot observations | **7** tasks (login, checkout, wizard, inbox, orders_table, todo, scroll_find); 800x600 RGB screenshot + viewport accessibility tree; reward 1.0 only on a correct final submission |
| Environment validator (reference replay, reward-hacking probe, determinism check) running across **N** episodes | **196** episodes per full validator run (28 per task), all 7 tasks PASS: 35/35 reference solves, 14/14 replays byte-identical, **0/140** successes for the three hacking probes; ~200 s wall time with 4 workers. CI runs a smaller config (3 seeds, 4 random episodes) |
| Scripted vs LLM agents task success | task-agnostic **scripted agent 5/70 = 7%** (95% CI 3-16%) vs **LLM agent (Claude Haiku via `claude -p`) 13/21 = 62%** (95% CI 41-79%); random 0/70; privileged reference 70/70 |

## Validator (`cu-env validate --workers 4`)

| task | solvable | deterministic | seed variety | random | submit-first | fill-everything | episodes | ok |
|---|---|---|---|---|---|---|---|---|
| login | 5/5 | yes | 20/20 | 0/10 | 0/5 | 0/5 | 28 | PASS |
| checkout | 5/5 | yes | 20/20 | 0/10 | 0/5 | 0/5 | 28 | PASS |
| wizard | 5/5 | yes | 20/20 | 0/10 | 0/5 | 0/5 | 28 | PASS |
| inbox | 5/5 | yes | 20/20 | 0/10 | 0/5 | 0/5 | 28 | PASS |
| orders_table | 5/5 | yes | 20/20 | 0/10 | 0/5 | 0/5 | 28 | PASS |
| todo | 5/5 | yes | 20/20 | 0/10 | 0/5 | 0/5 | 28 | PASS |
| scroll_find | 5/5 | yes | 20/20 | 0/10 | 0/5 | 0/5 | 28 | PASS |

Total 196 episodes, 197.5 s wall time, overall PASS. Sandbox: 0 requests blocked during validation (pages make none);
the unit test `test_external_network_is_blocked` shows an outbound `fetch` is aborted.

## Baselines (seeds 5000+, Wilson 95% intervals)

| task | reference (oracle) | scripted | random | LLM (Haiku) |
|---|---|---|---|---|
| login | 10/10 | 0/10 | 0/10 | 3/3 |
| checkout | 10/10 | 0/10 | 0/10 | 3/3 |
| wizard | 10/10 | 5/10 | 0/10 | 3/3 |
| inbox | 10/10 | 0/10 | 0/10 | 0/3 |
| orders_table | 10/10 | 0/10 | 0/10 | 1/3 |
| todo | 10/10 | 0/10 | 0/10 | 3/3 |
| scroll_find | 10/10 | 0/10 | 0/10 | 0/3 |
| **overall** | **70/70 = 100%** (95-100%) | **5/70 = 7%** (3-16%) | **0/70 = 0%** (0-5%) | **13/21 = 62%** (41-79%) |

Mean steps per episode for the oracle: 3.0 / 11.4 / 8.5 / 6.0 / 3.7 / 7.0 / 9.0 (same task order).
LLM run: 463 model calls, $0.1456 total as reported by the Claude Code CLI, 574 s wall time with 4 workers,
1 call timeout (retried) and 5 unparseable replies (became `noop()`).

The LLM sample is small (3 seeds per task) because each step is a model call; the interval reflects that.

## Failure modes seen (from `results/baseline_*.json`)
- **LLM, inbox**: in 4 steps it sent the right code, but as a reply to the wrong email (`reply_to` wrong, body
  right); in another seed it hit the 30-step limit before sending.
- **LLM, orders_table**: oscillated between "Previous page" and "Next page" until the 40-step limit without flagging.
- **LLM, scroll_find**: scrolled up and down past the target for all 50 steps without selecting it.
- **Scripted, login**: cannot read the password from the credentials table, submits with an empty password.
- **Scripted, checkout**: fills shipping correctly but never adds items to the cart (item names are not quoted).
- **Scripted, wizard**: ticks "Annual billing" even when the goal says to leave it unchecked (keyword match), so it
  solves only the annual-billing seeds (5/10).

## Not measured
- Training an RL policy on the environment (no GPU on the build machine): TBD.
- Cross-machine pixel determinism (macOS vs Linux CI fonts): TBD; CI checks determinism within its own machine.

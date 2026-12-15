# SPEC - single source of truth (version 1.0)

Owner: Omer. This file is frozen. If you think something here is wrong or unclear, open a GitHub
issue with the label `spec-question` and assign it to Omer. Do not "fix" it yourself and do not guess.

The rules and examples in this file are checked by the automated tests in `tests/`.

## 1. What the proof of concept must show

A simulator runs, a controller acts through a safety layer, a learning agent trains, and the numbers can be
produced from a fresh clone with the commands in the README.

Deliberately NOT part of the proof of concept (they are described in the design document and built in the
prototype phase): the scenarios `light`, `rush`, `surge`; the fuzzy controller; the DQN agent; the web
dashboard; the JSON decision log; sensor-failure fallback.

## 2. Simulator rules (owner of the code: Saleh)

### 2.1 Constants (`sim/constants.py`, import them, never retype them)

| Name | Value | Meaning |
| --- | --- | --- |
| `EPISODE_LEN` | 3600 | Seconds per episode |
| `DECISION_DT` | 5 | Seconds between two decisions (one `env.step` = 5 ticks) |
| `CLEARANCE_TIME` | 3 | All-red ticks right after a switch |
| `DISCHARGE_HEADWAY` | 2 | A green approach releases at most 1 vehicle every 2 s |
| `QUEUE_CAP` | 50 | Max vehicles waiting on one approach |
| `SWITCH_PENALTY` | 2.0 | Reward penalty per executed switch |

Approaches are indexed `0=N, 1=S, 2=E, 3=W`. Phase `0` = N and S are green. Phase `1` = E and W are green.
`PHASE_APPROACHES = {0: (0, 1), 1: (2, 3)}`. Action `0` = keep the phase, action `1` = switch.

### 2.2 Episode state

At `reset` the junction is empty and: `t = 0`, `phase = 0`, `phase_time = 0`, `clearance_left = 0`,
every approach has an empty FIFO queue, `last_departure[i] = -DISCHARGE_HEADWAY` for every approach, and all
counters (`arrived`, `served`, `dropped`, `switches`) are 0.

### 2.3 Random numbers (this must be followed exactly, the golden tests depend on it)

Use `random.Random(seed)` from the Python standard library (NOT numpy). Create it in `reset`.
`reset(seed=None)` uses the seed given to the constructor when `seed` is `None`, otherwise it uses the
given seed for this episode only. Calling `reset()` twice gives the same episode twice.

### 2.4 One decision step: `step(action)`

1. If `action` is not exactly `0` or `1`, raise `ValueError`.
2. If the episode is already finished (`t >= episode_len` at the end of an earlier step), raise `RuntimeError`.
3. If `action == 1`: `phase = 1 - phase`; `phase_time = 0`; `clearance_left = CLEARANCE_TIME`;
   `switches += 1`.
4. Run `decision_dt` ticks. One tick, in exactly this order:
   1. **Arrivals.** Draw four numbers `u0, u1, u2, u3 = rng.random()` (four separate calls, in the order
      N, S, E, W - always four draws per tick, even if a queue is full). For each approach `i`: if
      `u_i < rate_i / 3600.0` then `arrived += 1`; if the queue has fewer than `QUEUE_CAP` vehicles append the
      arrival time `t`, otherwise `dropped += 1`.
   2. **Departures.** If `clearance_left > 0`: `clearance_left -= 1` and nobody leaves. Otherwise, for each
      approach that is green in the current phase (in index order): if its queue is not empty and
      `t - last_departure[i] >= DISCHARGE_HEADWAY`, remove the oldest vehicle, its wait is
      `t - arrival_time`, set `last_departure[i] = t`, `served += 1`.
   3. `phase_time += 1`; `t += 1`.
5. `reward = -(sum of the four queue lengths after the 5 ticks) - SWITCH_PENALTY * (1 if action == 1 else 0)`
   as a Python `float`.
6. `done = (t >= episode_len)`.
7. Return `(state, reward, done, info)` with
   `info = {"switched": bool, "served": vehicles served during THIS step, "dropped": vehicles dropped during THIS step}`.

Notes: a vehicle that arrives in tick `t` can leave in the same tick `t` (arrivals come before departures) and
then has wait 0. `phase_time` counts the clearance ticks too. The safety layer is NOT inside the env: the env
accepts any action 0/1.

`state` is a `sim.state.State` with `queues` as a `tuple` of four `int`, `valid=True`.

`episode_len` and `decision_dt` are constructor arguments (defaults from the constants). Ticks always run in
blocks of `decision_dt`; the episode ends at the first step where `t >= episode_len`.

### 2.5 Metrics: `env.metrics()`

Can be called at any time. Returns a `dict` with exactly these keys in this order:

| Key | Definition |
| --- | --- |
| `avg_wait` | Mean wait over every vehicle that entered a queue (served or still waiting). A served vehicle waited `departure - arrival`. A vehicle still queued waited `t_now - arrival`. Dropped vehicles are not counted. `0.0` if there are no vehicles. |
| `max_wait` | Maximum of the four `max_wait_*` values |
| `max_wait_N/S/E/W` | Largest wait on that approach, served or still waiting, `0` if none |
| `throughput` | Number of vehicles that left (`served`) |
| `switches` | Number of executed switches |
| `dropped` | Vehicles that arrived at a full queue |
| `arrived` | All arrivals, including dropped ones |

Invariant: `arrived == throughput + (vehicles still queued) + dropped`.

## 3. Interfaces

```python
# sim/state.py (frozen)
State(queues: tuple, phase: int, phase_time: int, t: int, valid: bool = True)

# sim/env.py (Saleh)
class JunctionEnv:
    def __init__(self, scenario="normal", seed=0, episode_len=3600, decision_dt=5): ...
    def reset(self, seed=None) -> State: ...
    def step(self, action: int) -> tuple[State, float, bool, dict]: ...
    def metrics(self) -> dict: ...
    @property
    def state(self) -> State: ...        # the current state, same object type as reset() returns

# controllers/base.py (frozen)
class Controller(ABC):
    name: str
    def reset(self) -> None: ...         # called at the start of every episode
    def act(self, state: State) -> int: ...   # returns 0 or 1 (a plain int)

# safety/layer.py (Najmeldeen)
class SafetyLayer:
    def __init__(self, min_green=10, max_green=60): ...
    def filter(self, state: State, action: int) -> tuple[int, str | None]: ...

# eval/runner.py (frozen) - the ONLY episode loop, never write your own
run_episode(env, controller, safety=None, seed=None, record=False, on_step=None) -> EpisodeResult
# EpisodeResult(metrics: dict, safety_overrides: int, total_reward: float, history: list)
```

`run_episode` order of work for every decision: `requested = controller.act(state)` then
`final, reason = safety.filter(state, requested)` (skipped if `safety is None`) then
`env.step(final)`. `safety_overrides` counts the decisions where `reason is not None`.

## 4. Safety layer (owner: Najmeldeen)

`filter(state, action)` applies these rules in this order and returns `(final_action, reason)`:

1. `action` not exactly 0 or 1 -> `ValueError`.
2. `action == 1` and `state.phase_time < min_green` -> `(0, reason)` where `reason` starts with `"min_green"`.
3. `action == 0` and `state.phase_time >= max_green` -> `(1, reason)` where `reason` starts with `"max_green"`.
4. Otherwise `(action, None)`.

The reason is a short human-readable text, for example `"min_green: switch blocked, phase_time 5 < 10"`.
The constructor raises `ValueError` unless `0 <= min_green < max_green`. `final_action` is a plain `int`.

## 5. Controllers

### 5.1 Fixed-time (`controllers/fixed.py`, owner: Sai)

`name = "fixed"`. `FixedTimeController(green_time=30)`. `act` returns `1` if `state.phase_time >= green_time`,
else `0`. It ignores everything else.

### 5.2 Actuated rules (`controllers/actuated.py`, owner: Sai, STRETCH task)

`name = "actuated"`. `ActuatedController(min_green=10, max_green=60, gap=5)`. `act` checks these rules in order
and returns on the first one that applies:

1. `phase_time < min_green` -> `0`
2. `phase_time >= max_green` -> `1`
3. Let `green` = sum of the queues of the approaches that are green in `state.phase`, `red` = sum of the other two.
4. `green == 0 and red > 0` -> `1`
5. `red - green >= gap` -> `1`
6. otherwise `0`

## 6. Q-learning (owner: Omer)

### 6.1 State discretisation (`rl/discretise.py`)

`N_STATES = 96`. `discretise(state) -> int` with
`index = ((ns_bin * 4 + ew_bin) * 2 + phase) * 3 + time_bin`.

| Part | Rule |
| --- | --- |
| `ns_bin` | `ns = queues[0] + queues[1]`: `ns <= 2` -> 0; `3..6` -> 1; `7..12` -> 2; `>= 13` -> 3 |
| `ew_bin` | same bins for `ew = queues[2] + queues[3]` |
| `phase` | `state.phase` (0 or 1) |
| `time_bin` | `phase_time < 10` -> 0; `10..30` -> 1; `> 30` -> 2 |

Examples: all zero -> 0. `queues=(2,1,0,0)` -> 24. `(50,50,50,50)`, phase 1, `phase_time=100` -> 95.

### 6.2 Agent (`rl/qlearning.py`)

`QLearningController(alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.98, seed=0, training=False)`,
`name = "qlearning"`. It owns a NumPy array `self.q` of shape `(96, 2)`, initially zeros, and
`self._rng = random.Random(seed)`.

* `act(state)`: if `self.training` is True and `self._rng.random() < self.epsilon`, return `self._rng.randrange(2)`.
  Otherwise return the greedy action `int(q[s][1] > q[s][0])` (a tie gives 0). Always a plain `int`.
  The random number is drawn only when `training` is True.
* `update(s, a, r, s2, done)`: `target = r` if `done` else `r + gamma * max(q[s2])`;
  `q[s, a] += alpha * (target - q[s, a])`.
* `decay_epsilon()`: `epsilon = max(epsilon_min, epsilon * epsilon_decay)`.
* `save(path)`: `np.save(path, q)`.
* `load(path)` (class method): returns a controller with the loaded table, `epsilon=0.0`, `training=False`;
  raises `ValueError` if the shape is not `(96, 2)`.

### 6.3 Training loop (`rl/train.py`)

For `episode` in `0 .. episodes-1`: call `run_episode(env, agent, safety=SafetyLayer(), seed=seed + episode, on_step=learn)`
where `learn` calls `agent.update(discretise(state), final, reward, discretise(next_state), done)`.
IMPORTANT: learn the action that was EXECUTED (`final`, after the safety layer), not the requested one.
Log the row for the episode, THEN call `agent.decay_epsilon()`. The logged `epsilon` is therefore the
value that was used during that episode. The agent has `training=True` during training.

## 7. Command lines

### 7.1 `python -m eval.run` (Sai)

| Option | Default | Meaning |
| --- | --- | --- |
| `--controller` | required | One or more of `fixed`, `actuated`, `qlearning`, separated by commas |
| `--scenario` | `all` | `all` = `asymmetric` and `normal`, or a comma-separated list |
| `--seeds` | `0-2` | `0-2` -> 0,1,2; `0,2,5`; `3` |
| `--episode-len` | 3600 | Episode length in seconds |
| `--qtable` | none | Required when `qlearning` is used |
| `--no-safety` | off | Run without the safety layer |
| `--out` | required | Path of the per-episode CSV |

For every controller x scenario x seed: `env = JunctionEnv(scenario, seed=seed, episode_len=...)`, then
`run_episode(env, controller, safety=SafetyLayer() or None, seed=seed)`. Write the per-episode CSV
(`CSV_COLUMNS`) to `--out` and the summary CSV (`SUMMARY_COLUMNS`) next to it as `<name>_summary.csv`
(for `results/baseline.csv` -> `results/baseline_summary.csv`). Create missing folders. Print a readable table
of the summary to the screen. Bad arguments (unknown controller or scenario, bad seeds, `qlearning` without
`--qtable`) must exit with a non-zero status and must not create the output file; use `parser.error(...)`.
The `controller` column holds `controller.name`.

### 7.2 `python -m rl.train` (Omer)

Options: `--scenario` (`normal` or `asymmetric`, default `normal`), `--episodes` (200), `--episode-len` (3600),
`--seed` (0), `--alpha` (0.1), `--gamma` (0.95), `--epsilon-decay` (0.98), `--out` (default
`results/qtable_<scenario>.npy`), `--curve` (default `results/learning_curve_<scenario>.png`), `--log`
(default `results/training_log_<scenario>.csv`). The log CSV columns are
`episode,total_reward,avg_wait,epsilon,safety_overrides`.

### 7.3 `python -m scripts.plot_run` (Najmeldeen)

Options: `--controller` (`fixed`, `actuated` or `qlearning`, required), `--scenario` (`normal`/`asymmetric`, default
`normal`), `--seed` (0), `--episode-len` (3600), `--qtable`, `--out` (required). It runs ONE episode with the safety
layer and `record=True`, saves a PNG with two panels (top: the four queue lengths over time with a legend; bottom:
the signal phase over time, with a marker wherever the safety layer overrode the controller) and prints one line per
metric (`avg_wait`, `max_wait`, ..., `safety_overrides`) to the screen. Bad arguments exit non-zero and create no file.

## 8. CSV formats

Per-episode CSV columns, in this order (`eval.runner.CSV_COLUMNS`):
`controller, scenario, seed, avg_wait, max_wait, max_wait_N, max_wait_S, max_wait_E, max_wait_W, throughput, switches, dropped, arrived, safety_overrides`.

Summary CSV (`eval.runner.SUMMARY_COLUMNS`): `controller, scenario, n_seeds` and then for each of the 11 metrics
(the 10 metric keys and `safety_overrides`) a `<name>_mean` and a `<name>_std` column. One row per
(controller, scenario), sorted by controller then scenario (alphabetical). `std` is the SAMPLE standard deviation
(divide by n - 1), `0.0` when there is one seed. Means and stds are rounded to 4 decimals.

## 9. Who owns which file

| Owner | Files |
| --- | --- |
| Saleh | `sim/env.py` |
| Sai | `controllers/fixed.py`, `controllers/actuated.py` (stretch), `eval/metrics.py`, `eval/run.py`, `results/baseline*.csv` |
| Najmeldeen | `safety/layer.py`, `scripts/plot_run.py`, `README.md`, `requirements.txt` (only if Omer approves a change), plot images in `results/` |
| Omer | `rl/*.py`, Q-learning files in `results/`, and all FROZEN files below |
| Everyone | their own `contributions/<name>.md` |

FROZEN (nobody except Omer edits): `sim/constants.py`, `sim/state.py`, `sim/scenarios.py`, `controllers/base.py`,
`eval/runner.py`, `docs/SPEC.md`, `pytest.ini`, `.github/`, everything in `tests/`.
You may ADD new test files named `tests/test_<yourname>_extra.py`; you may not edit the given ones.

## 10. Definition of done for the proof of concept

`pytest` is green, `pytest -m integration` is green, the commands in the README work in a fresh clone, and the
tag `v0.1-design-poc` exists.

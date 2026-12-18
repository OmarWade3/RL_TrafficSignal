# RL_TrafficSignal

Adaptive traffic-signal control with reinforcement learning, compared against simpler controllers.
Group project for **SCSE3103 Cognitive Computing** (Universiti Teknologi Malaysia, 2026/2027 Semester 1).

| Member | Matric no. |
| --- | --- |
| Omer Haydar | A24CS0321 |
| Saleh Nabil | A24CS0028 |
| Najmeldeen Mohamed Eltigani | A24CS9001 |
| Sai Vajhra a/l Elangko | A24CS0182 |

## What this repository contains

A small simulator of one four-way junction, several signal controllers that all share one interface
(fixed-time, actuated rules, tabular Q-learning), an independent safety layer that every decision passes
through, and scripts that compare the controllers on the same scenarios.

This version is the **proof of concept** for the project design phase. It is a simulation only and is not
intended to control real traffic signals.

The complete rules of the simulator, all interfaces and all file formats are in
[`docs/SPEC.md`](docs/SPEC.md). Read it before changing anything.

## Folder layout

| Folder | Content |
| --- | --- |
| `sim/` | Junction simulator, scenarios, constants, the `State` object |
| `controllers/` | Controller interface, fixed-time controller, actuated controller |
| `safety/` | Safety layer (minimum and maximum green) |
| `rl/` | State discretisation, Q-learning agent, training script |
| `eval/` | Episode runner, summary statistics, evaluation command line |
| `scripts/` | Plot of one episode |
| `tests/` | Automated tests |
| `results/` | Generated results (CSV files, Q-table, plots) |
| `contributions/` | One contribution log per member |
| `docs/` | Specification |
| `viz/` | Optional visual viewer (local only, see below) |

## Setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests

```bash
pytest                    # unit tests
pytest -m stretch         # optional stretch tests
pytest -m integration     # final checks, after everything is merged
```

## Main commands

```bash
# compare controllers (writes results/baseline.csv and results/baseline_summary.csv)
python -m eval.run --controller fixed --scenario all --seeds 0-2 --out results/baseline.csv

# train the Q-learning agent on the normal scenario (takes a few seconds)
python -m rl.train --scenario normal --episodes 200

# evaluate the trained agent on both scenarios
python -m eval.run --controller qlearning --qtable results/qtable_normal.npy --scenario all --seeds 0-2 --out results/qlearning.csv

# plot queue lengths and signal phase of one episode
python -m scripts.plot_run --controller fixed --scenario normal --seed 0 --out results/run_fixed_normal_0.png
```

## Visual viewer (optional, local)

The `viz/` folder holds a browser view of the junction. It shows the queued cars, the signal lights and
where the safety layer overrides a controller, side by side for each controller. It also shows the
Q-learning agent's state, Q-values and learned policy, and its training curve. Nothing else in the
project depends on it, and deleting `viz/` removes it completely.

```bash
# 1. (once) train an agent into viz/output so results/ stays untouched
python -m rl.train --scenario normal --episodes 200 --out viz/output/qtable_normal.npy \
    --curve viz/output/learning_curve_normal.png --log viz/output/training_log_normal.csv

# 2. record episodes for the viewer (add --also-no-safety to compare runs without the safety layer)
python -m viz.export --qtable viz/output/qtable_normal.npy \
    --training-log viz/output/training_log_normal.csv --also-no-safety

# 3. open viz/index.html in a browser (no server needed)
```

Re-run step 2 after changing the code, then reload the page. `python -m viz.export --help` lists the
options. More detail is in [`viz/README.md`](viz/README.md).

## Scenarios

| Scenario | N | S | E | W | Meaning (vehicles per hour per approach) |
| --- | --- | --- | --- | --- | --- |
| `normal` | 350 | 350 | 350 | 350 | Balanced demand |
| `asymmetric` | 700 | 700 | 150 | 150 | A busy main road and a quiet side road |

## Limitations

One isolated junction, one lane per approach, no turning movements, no pedestrians, and synthetic arrivals.
Results show how the controllers behave under these assumptions, not on a real road.

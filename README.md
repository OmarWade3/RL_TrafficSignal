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

## Scenarios

| Scenario | N | S | E | W | Meaning (vehicles per hour per approach) |
| --- | --- | --- | --- | --- | --- |
| `normal` | 350 | 350 | 350 | 350 | Balanced demand |
| `asymmetric` | 700 | 700 | 150 | 150 | A busy main road and a quiet side road |

## Results (proof of concept)

| Controller | Scenario | Average wait mean (s) | Average wait std (s) | Maximum wait mean (s) | Throughput mean |
| --- | --- | ---: | ---: | ---: | ---: |
| fixed | asymmetric | 18.0854 | 1.6277 | 68.3333 | 1705.0000 |
| fixed | normal | 11.6199 | 0.2833 | 35.0000 | 1422.6667 |
| qlearning | asymmetric | 19.9704 | 0.8360 | 72.6667 | 1707.6667 |
| qlearning | normal | 6.3412 | 0.2980 | 26.6667 | 1427.6667 |

Across 200 training episodes, mean wait averaged 8.99 seconds over the first 10 episodes and 6.42 seconds over the last 10. Across three evaluation seeds, Q-learning reduced average wait in the normal scenario compared with fixed-time, but had slightly higher average wait in the asymmetric scenario.

## Limitations

One isolated junction, one lane per approach, no turning movements, no pedestrians, and synthetic arrivals.
Results show how the controllers behave under these assumptions, not on a real road.

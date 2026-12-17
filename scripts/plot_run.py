"""Run one episode through the safety layer, save a two-panel plot and print the metrics.

Owner: Najmeldeen. Usage and options: docs/SPEC.md section 7.3.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen needed; must come before pyplot
import matplotlib.pyplot as plt

from controllers.actuated import ActuatedController
from controllers.fixed import FixedTimeController
from eval.runner import run_episode
from rl.qlearning import QLearningController
from safety.layer import SafetyLayer
from sim.constants import APPROACH_NAMES, EPISODE_LEN
from sim.env import JunctionEnv


def save_plot(history, title, path):
    """Top panel: queue lengths. Bottom panel: phase, with a red x at every override."""
    times = [row["t"] for row in history]
    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(12, 7), height_ratios=[3, 1]
    )

    for i, name in enumerate(APPROACH_NAMES):
        top.plot(times, [row["queues"][i] for row in history], label=name)
    top.set_title(title)
    top.set_ylabel("Vehicles waiting")
    top.legend(title="Approach", loc="upper right")

    # history["phase"] is the phase before the decision, so hold it until the next one
    bottom.step(times, [row["phase"] for row in history], where="post")
    overrides = [row for row in history if row["reason"] is not None]
    bottom.plot(
        [row["t"] for row in overrides],
        [row["phase"] for row in overrides],
        "rx",
        label="safety override",
    )
    bottom.set_yticks([0, 1], ["N/S green", "E/W green"])
    bottom.set_ylim(-0.3, 1.8)  # headroom so the legend hides no markers
    bottom.set_xlabel("Time (s)")
    if overrides:
        bottom.legend(loc="upper right")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, format="png")
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Plot one episode of a signal controller.")
    parser.add_argument("--controller", required=True, choices=["fixed", "actuated", "qlearning"])
    parser.add_argument("--scenario", default="normal", choices=["normal", "asymmetric"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-len", type=int, default=EPISODE_LEN)
    parser.add_argument("--qtable")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.episode_len <= 0:
        parser.error("--episode-len must be positive")

    if args.controller == "fixed":
        controller = FixedTimeController()
    elif args.controller == "actuated":
        controller = ActuatedController()
    else:
        if args.qtable is None:
            parser.error("--qtable is required for qlearning")
        try:
            controller = QLearningController.load(args.qtable)
        except (OSError, ValueError) as error:
            parser.error(f"cannot load --qtable: {error}")

    env = JunctionEnv(args.scenario, seed=args.seed, episode_len=args.episode_len)
    result = run_episode(env, controller, safety=SafetyLayer(), seed=args.seed, record=True)

    title = f"{args.controller}, {args.scenario} scenario, seed {args.seed}"
    save_plot(result.history, title, Path(args.out))

    for key, value in result.metrics.items():
        print(f"{key}: {value}")
    print(f"safety_overrides: {result.safety_overrides}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

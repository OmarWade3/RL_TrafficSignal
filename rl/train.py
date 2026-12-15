"""TRAINING SCRIPT - OWNER: Omer.

Usage (see docs/SPEC.md section 7.2):
    python -m rl.train --scenario normal --episodes 200
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.runner import run_episode
from rl.discretise import discretise
from rl.qlearning import QLearningController
from safety.layer import SafetyLayer
from sim.env import JunctionEnv


LOG_COLUMNS = ["episode", "total_reward", "avg_wait", "epsilon", "safety_overrides"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train a tabular Q-learning traffic signal controller.")
    parser.add_argument("--scenario", choices=("normal", "asymmetric"), default="normal")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--episode-len", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-decay", type=float, default=0.98)
    parser.add_argument("--out", default=None)
    parser.add_argument("--curve", default=None)
    parser.add_argument("--log", default=None)
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.episode_len <= 0:
        parser.error("--episode-len must be positive")

    out_path = Path(args.out or f"results/qtable_{args.scenario}.npy")
    curve_path = Path(args.curve or f"results/learning_curve_{args.scenario}.png")
    log_path = Path(args.log or f"results/training_log_{args.scenario}.csv")
    for path in (out_path, curve_path, log_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    env = JunctionEnv(args.scenario, seed=args.seed, episode_len=args.episode_len)
    agent = QLearningController(alpha=args.alpha, gamma=args.gamma, epsilon_decay=args.epsilon_decay,
                                seed=args.seed, training=True)
    safety = SafetyLayer()
    rows = []
    avg_waits = []

    for episode in range(args.episodes):
        def learn(state, requested, final, reward, next_state, done):
            agent.update(discretise(state), final, reward, discretise(next_state), done)

        epsilon_used = agent.epsilon
        result = run_episode(env, agent, safety=safety, seed=args.seed + episode, on_step=learn)
        row = {
            "episode": episode,
            "total_reward": result.total_reward,
            "avg_wait": result.metrics["avg_wait"],
            "epsilon": epsilon_used,
            "safety_overrides": result.safety_overrides,
        }
        rows.append(row)
        avg_waits.append(row["avg_wait"])
        agent.decay_epsilon()

    agent.save(out_path)
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots()
    ax.plot(range(args.episodes), avg_waits)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Average wait (seconds)")
    ax.set_title(f"Q-learning training: {args.scenario}")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(curve_path)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

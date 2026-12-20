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
    parser.add_argument("--scenario", choices=("normal", "asymmetric", "mixed"), default="normal")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--episode-len", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed-base", type=int, default=None,
                        help="base environment seed; episode i uses seed-base + i")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-decay", type=float, default=0.98)
    parser.add_argument("--switch-penalty", type=float, default=0.0,
                        help="extra training reward penalty for each executed switch")
    parser.add_argument("--out-dir", default=None, help="directory for default Q-table, curve, and log paths")
    parser.add_argument("--out", default=None)
    parser.add_argument("--curve", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--override-counts-out", default=None,
                        help="optional CSV path for per-episode blocked and forced switch counts")
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.episode_len <= 0:
        parser.error("--episode-len must be positive")
    if args.switch_penalty < 0:
        parser.error("--switch-penalty must be non-negative")

    out_dir = Path(args.out_dir or "results")
    out_path = Path(args.out) if args.out else out_dir / f"qtable_{args.scenario}.npy"
    curve_path = Path(args.curve) if args.curve else out_dir / f"learning_curve_{args.scenario}.png"
    log_path = Path(args.log) if args.log else out_dir / f"training_log_{args.scenario}.csv"
    for path in (out_path, curve_path, log_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.override_counts_out:
        Path(args.override_counts_out).parent.mkdir(parents=True, exist_ok=True)

    agent = QLearningController(alpha=args.alpha, gamma=args.gamma, epsilon_decay=args.epsilon_decay,
                                seed=args.seed, training=True)
    rows = []
    override_rows = []
    avg_waits = []
    seed_base = args.seed if args.seed_base is None else args.seed_base

    for episode in range(args.episodes):
        episode_scenario = ("normal" if episode % 2 == 0 else "asymmetric") if args.scenario == "mixed" else args.scenario
        episode_seed = seed_base + episode
        env = JunctionEnv(episode_scenario, seed=episode_seed, episode_len=args.episode_len)
        safety = SafetyLayer()

        def learn(state, requested, final, reward, next_state, done):
            shaped_reward = reward - args.switch_penalty if final == 1 else reward
            agent.update(discretise(state), final, shaped_reward, discretise(next_state), done)

        epsilon_used = agent.epsilon
        result = run_episode(env, agent, safety=safety, seed=episode_seed, on_step=learn)
        row = {
            "episode": episode,
            "total_reward": result.total_reward,
            "avg_wait": result.metrics["avg_wait"],
            "epsilon": epsilon_used,
            "safety_overrides": result.safety_overrides,
        }
        rows.append(row)
        avg_waits.append(row["avg_wait"])
        override_rows.append({
            "episode": episode,
            "seed": episode_seed,
            "scenario": episode_scenario,
            "blocked_switches": safety.blocked_switches,
            "forced_switches": safety.forced_switches,
        })
        agent.decay_epsilon()

    agent.save(out_path)
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if args.override_counts_out:
        override_path = Path(args.override_counts_out)
        with override_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "episode", "seed", "scenario", "blocked_switches", "forced_switches",
            ])
            writer.writeheader()
            writer.writerows(override_rows)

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

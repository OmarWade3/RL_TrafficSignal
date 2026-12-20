"""EVALUATION COMMAND LINE - OWNER: Sai.

Usage (see docs/SPEC.md section 7.1):
    python -m eval.run --controller fixed --scenario all --seeds 0-2 --out results/baseline.csv

Runs every controller x scenario x seed through eval.runner.run_episode, writes the
per-episode CSV to --out and the summary CSV next to it as <name>_summary.csv, and
prints the summary as a table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from controllers.actuated import ActuatedController
from controllers.fixed import FixedTimeController
from eval.metrics import summarise, write_csv
from eval.runner import CSV_COLUMNS, METRIC_KEYS, SUMMARY_COLUMNS, run_episode
from rl.qlearning import QLearningController
from safety.layer import SafetyLayer
from sim.constants import EPISODE_LEN
from sim.env import JunctionEnv
from sim.scenarios import SCENARIOS

CONTROLLERS = ("fixed", "actuated", "qlearning")
ALL_SCENARIOS = ("asymmetric", "normal")
OVERRIDE_COUNT_COLUMNS = ["controller", "scenario", "seed", "blocked_switches", "forced_switches"]


def parse_seeds(text: str) -> list:
    """'0-2' -> [0, 1, 2];  '0,2,5' -> [0, 2, 5];  '3' -> [3].  Bad input -> ValueError."""
    seeds = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty seed in '{text}'")
        if "-" in part:
            start_text, _, end_text = part.partition("-")
            if not (start_text.isdigit() and end_text.isdigit()):
                raise ValueError(f"bad seed range '{part}'")
            start, end = int(start_text), int(end_text)
            if start > end:
                raise ValueError(f"seed range '{part}' goes backwards")
            seeds.extend(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"bad seed '{part}'")
            seeds.append(int(part))
    return seeds


def make_controller(name: str, qtable=None):
    """Return a controller instance for 'fixed', 'actuated' or 'qlearning'."""
    if name == "fixed":
        return FixedTimeController()
    if name == "actuated":
        return ActuatedController()
    if name == "qlearning":
        if qtable is None:
            raise ValueError("the qlearning controller needs a Q-table path (--qtable)")
        return QLearningController.load(qtable)
    raise ValueError(f"unknown controller '{name}', choose from {', '.join(CONTROLLERS)}")


def _split_list(text: str) -> list:
    return [item.strip() for item in text.split(",") if item.strip()]


def summary_path(out: Path) -> Path:
    """results/baseline.csv -> results/baseline_summary.csv"""
    return out.with_name(f"{out.stem}_summary{out.suffix or '.csv'}")


def print_table(summary: list) -> None:
    headers = ["controller", "scenario", "n_seeds", "avg_wait", "max_wait",
               "throughput", "switches", "dropped", "safety_overrides"]
    table = []
    for s in summary:
        line = [s["controller"], s["scenario"], str(s["n_seeds"])]
        for key in headers[3:]:
            line.append(f"{s[f'{key}_mean']:.2f} +/- {s[f'{key}_std']:.2f}")
        table.append(line)
    widths = [max(len(h), *(len(row[i]) for row in table)) for i, h in enumerate(headers)]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for line in table:
        print("  ".join(cell.ljust(w) for cell, w in zip(line, widths)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate signal controllers on the junction simulator.")
    parser.add_argument("--controller", required=True,
                        help="one or more of fixed, actuated, qlearning, separated by commas")
    parser.add_argument("--scenario", default="all",
                        help="'all' (asymmetric and normal) or a comma-separated list")
    parser.add_argument("--seeds", default="0-2", help="e.g. 0-2, 0,2,5 or 3")
    parser.add_argument("--episode-len", type=int, default=EPISODE_LEN, help="episode length in seconds")
    parser.add_argument("--qtable", default=None, help="Q-table .npy file (required for qlearning)")
    parser.add_argument("--no-safety", action="store_true", help="run without the safety layer")
    parser.add_argument("--out", required=True, help="path of the per-episode CSV")
    parser.add_argument("--override-counts-out", default=None,
                        help="optional CSV path for separate min-green and max-green override counts")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    controller_names = _split_list(args.controller)
    if not controller_names:
        parser.error("--controller needs at least one controller")
    for name in controller_names:
        if name not in CONTROLLERS:
            parser.error(f"unknown controller '{name}', choose from {', '.join(CONTROLLERS)}")
    if "qlearning" in controller_names:
        if args.qtable is None:
            parser.error("--qtable is required when the qlearning controller is used")
        if not Path(args.qtable).is_file():
            parser.error(f"Q-table file not found: {args.qtable}")

    scenarios = list(ALL_SCENARIOS) if args.scenario == "all" else _split_list(args.scenario)
    if not scenarios:
        parser.error("--scenario needs at least one scenario")
    for scenario in scenarios:
        if scenario not in SCENARIOS:
            parser.error(f"unknown scenario '{scenario}', choose from all, {', '.join(sorted(SCENARIOS))}")

    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as err:
        parser.error(f"bad --seeds: {err}")

    if args.episode_len <= 0:
        parser.error("--episode-len must be positive")

    try:
        controllers = [make_controller(name, args.qtable) for name in controller_names]
    except ValueError as err:
        parser.error(str(err))

    rows = []
    override_rows = []
    for controller in controllers:
        for scenario in scenarios:
            for seed in seeds:
                env = JunctionEnv(scenario, seed=seed, episode_len=args.episode_len)
                safety = None if args.no_safety else SafetyLayer()
                result = run_episode(env, controller, safety=safety, seed=seed)
                row = {"controller": controller.name, "scenario": scenario, "seed": seed}
                row.update({key: result.metrics[key] for key in METRIC_KEYS})
                row["safety_overrides"] = result.safety_overrides
                rows.append(row)
                override_rows.append({
                    "controller": controller.name,
                    "scenario": scenario,
                    "seed": seed,
                    "blocked_switches": safety.blocked_switches if safety is not None else 0,
                    "forced_switches": safety.forced_switches if safety is not None else 0,
                })

    out = Path(args.out)
    summary = summarise(rows)
    write_csv(out, rows, CSV_COLUMNS)
    write_csv(summary_path(out), summary, SUMMARY_COLUMNS)
    if args.override_counts_out:
        write_csv(args.override_counts_out, override_rows, OVERRIDE_COUNT_COLUMNS)

    print_table(summary)
    print(f"\nWrote {len(rows)} episodes to {out} and the summary to {summary_path(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

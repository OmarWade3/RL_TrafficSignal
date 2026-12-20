"""Reproduce the multi-scenario v0.2 training and evaluation experiment.

Run with ``python -m rl.run_v02_experiment``. Add
``--with-penalty-sensitivity`` to run the optional mixed-agent penalty study.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS = Path("results/v02")
TEST_SEEDS = range(3000, 3030)
METRICS = [
    "avg_wait", "max_wait", "throughput", "switches", "safety_overrides",
    "max_wait_N", "max_wait_S", "max_wait_E", "max_wait_W",
    "blocked_switches", "forced_switches",
]
LABELS = ("fixed", "agent_A", "agent_B", "agent_C")
SCENARIOS = ("normal", "asymmetric")
AGENT_RUNS = (
    ("agent_A", "normal", "qtable_normal.npy"),
    ("agent_B", "asymmetric", "qtable_asymmetric.npy"),
    ("agent_C", "mixed", "qtable_mixed.npy"),
)


def call_module(module: str, args: list[str]) -> None:
    command = [sys.executable, "-m", module, *args]
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout, end="")
    if result.returncode:
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        raise RuntimeError(f"command failed with exit code {result.returncode}: {module}")


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def train(label: str, scenario: str, qtable_name: str, switch_penalty: float = 0.0) -> float:
    override_path = RESULTS / f"training_overrides_{label}.csv"
    args = [
        "--scenario", scenario,
        "--episodes", "200",
        "--seed-base", "1000",
        "--out-dir", str(RESULTS),
        "--override-counts-out", str(override_path),
    ]
    if qtable_name != f"qtable_{scenario}.npy":
        args.extend([
            "--out", str(RESULTS / qtable_name),
            "--curve", str(RESULTS / f"learning_curve_{label}.png"),
            "--log", str(RESULTS / f"training_log_{label}.csv"),
        ])
    if switch_penalty:
        args.extend(["--switch-penalty", str(switch_penalty)])
    started = time.perf_counter()
    call_module("rl.train", args)
    seconds = time.perf_counter() - started
    print(f"Training {label} took {seconds:.3f} seconds", flush=True)
    return seconds


def evaluate(label: str, qtable: Path | None = None, *, seeds: str = "3000-3029",
             prefix: str = "eval") -> None:
    out_path = RESULTS / f"{prefix}_{label}.csv"
    override_path = RESULTS / f"{prefix}_{label}_override_counts.csv"
    args = ["--controller", "fixed" if qtable is None else "qlearning",
            "--scenario", "all", "--seeds", seeds, "--out", str(out_path),
            "--override-counts-out", str(override_path)]
    if qtable is not None:
        args.extend(["--qtable", str(qtable)])
    call_module("eval.run", args)


def build_comparison(training_times: list[dict]) -> list[dict]:
    fixed = read_rows(RESULTS / "eval_fixed.csv")
    fixed_by_key = {(row["scenario"], row["seed"]): float(row["avg_wait"]) for row in fixed}
    seconds_by_run = {row["run"]: float(row["seconds"]) for row in training_times}
    all_comparison = []

    for label in LABELS:
        episode_rows = read_rows(RESULTS / f"eval_{label}.csv")
        override_rows = read_rows(RESULTS / f"eval_{label}_override_counts.csv")
        counts_by_key = {(row["scenario"], row["seed"]): row for row in override_rows}
        for scenario in SCENARIOS:
            group = [row for row in episode_rows if row["scenario"] == scenario]
            if len(group) != 30:
                raise ValueError(f"expected 30 {scenario} test seeds for {label}, found {len(group)}")
            for row in group:
                counts = counts_by_key[(scenario, row["seed"])]
                row["blocked_switches"] = counts["blocked_switches"]
                row["forced_switches"] = counts["forced_switches"]

            out = {
                "controller": label,
                "scenario": scenario,
                "n_seeds": len(group),
                "training_time_seconds": seconds_by_run.get(label, 0.0),
            }
            for metric in METRICS:
                values = [float(row[metric]) for row in group]
                out[f"{metric}_mean"] = round(statistics.mean(values), 4)
                out[f"{metric}_std"] = round(statistics.stdev(values), 4) if len(values) > 1 else 0.0

            diffs = [
                float(row["avg_wait"]) - fixed_by_key[(scenario, row["seed"])]
                for row in group
            ] if label != "fixed" else [0.0] * len(group)
            out["avg_wait_diff_vs_fixed_mean"] = round(statistics.mean(diffs), 4)
            out["n_seeds_worse_vs_fixed"] = sum(diff > 0 for diff in diffs)
            all_comparison.append(out)

    columns = ["controller", "scenario", "n_seeds", "training_time_seconds"]
    for metric in METRICS:
        columns.extend([f"{metric}_mean", f"{metric}_std"])
    columns.extend(["avg_wait_diff_vs_fixed_mean", "n_seeds_worse_vs_fixed"])
    write_rows(RESULTS / "comparison.csv", all_comparison, columns)
    return all_comparison


def plot_comparison(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        data = [row for row in rows if row["scenario"] == scenario]
        means = [row["avg_wait_mean"] for row in data]
        stds = [row["avg_wait_std"] for row in data]
        axis.bar(["Fixed", "Agent A", "Agent B", "Agent C"], means, yerr=stds, capsize=4)
        axis.set_title(scenario.capitalize())
        axis.set_xlabel("Controller")
        axis.set_ylabel("Average wait (seconds)")
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison_avg_wait.png", dpi=140)
    plt.close(fig)


def run_penalty_sensitivity(training_times: list[dict]) -> None:
    for penalty in (0, 10, 20):
        label = f"penalty_{penalty}"
        qtable = RESULTS / f"qtable_mixed_{label}.npy"
        seconds = train(label, "mixed", qtable.name, switch_penalty=float(penalty))
        training_times.append({
            "run": label,
            "scenario": "mixed",
            "episodes": 200,
            "seed_start": 1000,
            "seed_end": 1199,
            "switch_penalty": penalty,
            "seconds": round(seconds, 3),
        })
        eval_path = RESULTS / f"{label}.csv"
        call_module("eval.run", [
            "--controller", "qlearning", "--qtable", str(qtable), "--scenario", "all",
            "--seeds", "3000-3029", "--out", str(eval_path),
            "--override-counts-out", str(RESULTS / f"{label}_override_counts.csv"),
        ])

    penalty_rows = []
    for penalty in (0, 10, 20):
        label = f"penalty_{penalty}"
        episodes = read_rows(RESULTS / f"{label}.csv")
        counts = read_rows(RESULTS / f"{label}_override_counts.csv")
        count_map = {(row["scenario"], row["seed"]): row for row in counts}
        for scenario in SCENARIOS:
            group = [row for row in episodes if row["scenario"] == scenario]
            for row in group:
                row.update(count_map[(scenario, row["seed"])])
            out = {"switch_penalty": penalty, "scenario": scenario, "n_seeds": len(group)}
            for metric in ("avg_wait", "switches", "safety_overrides", "blocked_switches", "forced_switches"):
                values = [float(row[metric]) for row in group]
                out[f"{metric}_mean"] = round(statistics.mean(values), 4)
                out[f"{metric}_std"] = round(statistics.stdev(values), 4) if len(values) > 1 else 0.0
            penalty_rows.append(out)
    penalty_columns = ["switch_penalty", "scenario", "n_seeds"]
    for metric in ("avg_wait", "switches", "safety_overrides", "blocked_switches", "forced_switches"):
        penalty_columns.extend([f"{metric}_mean", f"{metric}_std"])
    write_rows(RESULTS / "penalty_comparison.csv", penalty_rows, penalty_columns)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train and compare the v0.2 traffic controllers.")
    parser.add_argument("--with-penalty-sensitivity", action="store_true",
                        help="also train/evaluate mixed agents with extra switch penalties 0, 10, and 20")
    parser.add_argument("--penalty-only", action="store_true",
                        help="run only optional penalty sensitivity using existing base experiment outputs")
    parser.add_argument("--summarize-only", action="store_true",
                        help="rebuild comparison.csv and its chart from existing eval and timing CSVs")
    args = parser.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)

    time_path = RESULTS / "training_times.csv"
    if args.penalty_only:
        if not time_path.is_file():
            parser.error("--penalty-only requires results/v02/training_times.csv from the base experiment")
        training_times = read_rows(time_path)
        run_penalty_sensitivity(training_times)
        time_columns = ["run", "scenario", "episodes", "seed_start", "seed_end", "switch_penalty", "seconds"]
        write_rows(time_path, training_times, time_columns)
        print(f"Wrote optional penalty comparisons to {RESULTS / 'penalty_comparison.csv'}")
        return 0

    if args.summarize_only:
        if not time_path.is_file():
            parser.error("--summarize-only requires results/v02/training_times.csv")
        comparison = build_comparison(read_rows(time_path))
        plot_comparison(comparison)
        print(f"Wrote comparison to {RESULTS / 'comparison.csv'} and chart to {RESULTS / 'comparison_avg_wait.png'}")
        return 0

    training_times = []
    runs = AGENT_RUNS
    for label, scenario, qtable in runs:
        seconds = train(label, scenario, qtable)
        training_times.append({
            "run": label,
            "scenario": scenario,
            "episodes": 200,
            "seed_start": 1000,
            "seed_end": 1199,
            "switch_penalty": 0,
            "seconds": round(seconds, 3),
        })

    evaluate("fixed", seeds="2000-2009", prefix="validation")
    for label, scenario, qtable in runs:
        evaluate(label, RESULTS / qtable, seeds="2000-2009", prefix="validation")

    evaluate("fixed")
    for label, scenario, qtable in runs:
        evaluate(label, RESULTS / qtable)

    comparison = build_comparison(training_times)
    plot_comparison(comparison)

    if args.with_penalty_sensitivity:
        run_penalty_sensitivity(training_times)

    time_columns = ["run", "scenario", "episodes", "seed_start", "seed_end", "switch_penalty", "seconds"]
    write_rows(time_path, training_times, time_columns)
    print(f"Wrote comparison to {RESULTS / 'comparison.csv'} and chart to {RESULTS / 'comparison_avg_wait.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

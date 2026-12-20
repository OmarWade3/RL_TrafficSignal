"""Tune mixed-agent switch penalties on validation seeds, then test the winner.

Runs 200-episode mixed training with three independent Q-learning RNG seeds
for each penalty. Validation uses seeds 2000-2009. Only the selected penalty
is evaluated on test seeds 3000-3029.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
import time
from pathlib import Path


PENALTIES = (0, 20, 50, 75, 100, 150)
TRAINING_SEEDS = (0, 1, 2)
TRAINING_SEED_BASES = (1000, 1200, 1400)
SCENARIOS = ("normal", "asymmetric")
OUT = Path("results/v02/penalty_sweep")


def invoke(module: str, args: list[str]) -> None:
    command = [sys.executable, "-m", module, *args]
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout, end="")
    if result.returncode:
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        raise RuntimeError(f"command failed: {module}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], key: str) -> tuple[float, float]:
    values = [float(row[key]) for row in rows]
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def train_and_validate() -> tuple[int, list[dict]]:
    validation_rows = []
    for penalty in PENALTIES:
        for training_seed, seed_base in zip(TRAINING_SEEDS, TRAINING_SEED_BASES):
            label = f"penalty_{penalty}_seed_{training_seed}"
            table = OUT / f"qtable_{label}.npy"
            start = time.perf_counter()
            invoke("rl.train", [
                "--scenario", "mixed", "--episodes", "200",
                "--seed", str(training_seed), "--seed-base", str(seed_base),
                "--switch-penalty", str(penalty), "--out", str(table),
                "--curve", str(OUT / f"learning_curve_{label}.png"),
                "--log", str(OUT / f"training_log_{label}.csv"),
                "--override-counts-out", str(OUT / f"training_overrides_{label}.csv"),
            ])
            elapsed = time.perf_counter() - start
            for scenario in SCENARIOS:
                eval_path = OUT / f"validation_{label}_{scenario}.csv"
                invoke("eval.run", [
                    "--controller", "qlearning", "--qtable", str(table),
                    "--scenario", scenario, "--seeds", "2000-2009",
                    "--out", str(eval_path),
                    "--override-counts-out", str(OUT / f"validation_{label}_{scenario}_overrides.csv"),
                ])
                for row in read_csv(eval_path):
                    row["switch_penalty"] = penalty
                    row["training_seed"] = training_seed
                    row["training_seed_base"] = seed_base
                    row["training_seconds"] = round(elapsed, 3)
                    validation_rows.append(row)

    raw_columns = list(validation_rows[0])
    write_csv(OUT / "validation_all.csv", validation_rows, raw_columns)

    by_penalty_scenario = []
    ranking = []
    for penalty in PENALTIES:
        scenario_means = {}
        for scenario in SCENARIOS:
            group = [r for r in validation_rows
                     if int(r["switch_penalty"]) == penalty and r["scenario"] == scenario]
            wait_mean, wait_std = summarize(group, "avg_wait")
            switch_mean, switch_std = summarize(group, "switches")
            override_mean, override_std = summarize(group, "safety_overrides")
            scenario_means[scenario] = wait_mean
            by_penalty_scenario.append({
                "switch_penalty": penalty,
                "scenario": scenario,
                "n_evaluations": len(group),
                "avg_wait_mean": round(wait_mean, 4),
                "avg_wait_std": round(wait_std, 4),
                "switches_mean": round(switch_mean, 4),
                "switches_std": round(switch_std, 4),
                "safety_overrides_mean": round(override_mean, 4),
                "safety_overrides_std": round(override_std, 4),
            })
        ranking.append({
            "switch_penalty": penalty,
            "normal_avg_wait_mean": round(scenario_means["normal"], 4),
            "asymmetric_avg_wait_mean": round(scenario_means["asymmetric"], 4),
            "equal_scenario_avg_wait": round(statistics.mean(scenario_means.values()), 4),
        })

    write_csv(OUT / "validation_summary.csv", by_penalty_scenario, list(by_penalty_scenario[0]))
    ranking.sort(key=lambda r: (r["equal_scenario_avg_wait"], r["switch_penalty"]))
    for rank, row in enumerate(ranking, start=1):
        row["rank"] = rank
    write_csv(OUT / "validation_ranking.csv", ranking,
              ["rank", "switch_penalty", "normal_avg_wait_mean", "asymmetric_avg_wait_mean",
               "equal_scenario_avg_wait"])
    selected = int(ranking[0]["switch_penalty"])
    write_csv(OUT / "selected_penalty.csv", [{
        "selection_metric": "equal weight mean avg_wait across normal and asymmetric validation rows",
        "selected_switch_penalty": selected,
        "training_seeds": ",".join(map(str, TRAINING_SEEDS)),
        "validation_seeds": "2000-2009",
    }], ["selection_metric", "selected_switch_penalty", "training_seeds", "validation_seeds"])
    return selected, validation_rows


def test_selected(selected: int) -> None:
    rows = []
    for training_seed, seed_base in zip(TRAINING_SEEDS, TRAINING_SEED_BASES):
        label = f"penalty_{selected}_seed_{training_seed}"
        table = OUT / f"qtable_{label}.npy"
        for scenario in SCENARIOS:
            eval_path = OUT / f"test_{label}_{scenario}.csv"
            invoke("eval.run", [
                "--controller", "qlearning", "--qtable", str(table),
                "--scenario", scenario, "--seeds", "3000-3029",
                "--out", str(eval_path),
                "--override-counts-out", str(OUT / f"test_{label}_{scenario}_overrides.csv"),
            ])
            for row in read_csv(eval_path):
                row["switch_penalty"] = selected
                row["training_seed"] = training_seed
                row["training_seed_base"] = seed_base
                rows.append(row)

    write_csv(OUT / "test_selected_all.csv", rows, list(rows[0]))
    summary = []
    for scenario in SCENARIOS:
        group = [r for r in rows if r["scenario"] == scenario]
        out = {"switch_penalty": selected, "scenario": scenario, "n_evaluations": len(group),
               "n_test_seeds": 30, "n_training_seeds": len(TRAINING_SEEDS)}
        for metric in ("avg_wait", "max_wait", "throughput", "switches", "safety_overrides"):
            mean, std = summarize(group, metric)
            out[f"{metric}_mean"] = round(mean, 4)
            out[f"{metric}_std"] = round(std, 4)
        summary.append(out)
    write_csv(OUT / "test_selected_summary.csv", summary, list(summary[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    selected, _ = train_and_validate()
    print(f"Selected penalty {selected} from validation; evaluating it once on test seeds.", flush=True)
    test_selected(selected)
    (OUT / "README.md").write_text(
        "# Mixed-agent penalty sweep\n\n"
        "Each penalty (0, 20, 50, 75, 100, 150) was trained for 200 episodes with three "
        "independent Q-learning RNG seeds (0, 1, 2). Environment training seed bases were "
        "1000, 1200, and 1400, respectively. All settings were evaluated on validation "
        "seeds 2000-2009 in both scenarios. Selection used the equally weighted mean of "
        "normal and asymmetric validation avg_wait means. Only the selected penalty was "
        "evaluated on test seeds 3000-3029, once for each of the three trained tables.\n\n"
        "The training-only penalty is subtracted from the Q-learning update reward when a "
        "switch is executed after safety filtering. Simulator rewards are unchanged. See "
        "`validation_ranking.csv`, `selected_penalty.csv`, and `test_selected_summary.csv`.\n",
        encoding="utf-8",
    )
    print(f"Sweep finished. Results: {OUT}", flush=True)


if __name__ == "__main__":
    main()

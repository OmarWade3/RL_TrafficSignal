"""SUMMARY STATISTICS - OWNER: Sai.

Summary rows and CSV writing for the evaluation (see docs/SPEC.md section 8).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from eval.runner import SUMMARY_COLUMNS, SUMMARY_KEYS


def _mean_and_sample_std(values: list) -> tuple:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(variance)


def summarise(rows: list) -> list:
    """Group per-episode rows by (controller, scenario) and return summary rows.

    One row per (controller, scenario), sorted alphabetically by controller then
    scenario, with the columns of SUMMARY_COLUMNS in that order. The std is the
    sample standard deviation (n - 1), 0.0 for a single seed. Values are rounded
    to 4 decimals.
    """
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["controller"], r["scenario"]), []).append(r)

    summary = []
    for (controller, scenario) in sorted(groups):
        group = groups[(controller, scenario)]
        out = {"controller": controller, "scenario": scenario, "n_seeds": len(group)}
        for key in SUMMARY_KEYS:
            mean, std = _mean_and_sample_std([float(r[key]) for r in group])
            out[f"{key}_mean"] = round(mean, 4)
            out[f"{key}_std"] = round(std, 4)
        summary.append({col: out[col] for col in SUMMARY_COLUMNS})
    return summary


def write_csv(path, rows: list, columns: list) -> None:
    """Write rows (list of dicts) to a CSV file with exactly these columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

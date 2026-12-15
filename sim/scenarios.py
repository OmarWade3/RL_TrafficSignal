"""FROZEN FILE (owner: Omer). Do not edit.

Arrival rates in vehicles per hour for approaches (N, S, E, W).
The proof of concept uses only these two scenarios. More scenarios
(light, rush, surge) are described in the design document and are added
in the prototype phase.
"""
from __future__ import annotations

SCENARIOS = {
    "normal": (350, 350, 350, 350),
    "asymmetric": (700, 700, 150, 150),
}


def get_rates(name: str) -> tuple:
    try:
        return SCENARIOS[name]
    except KeyError:
        raise KeyError(f"unknown scenario '{name}', choose one of {sorted(SCENARIOS)}") from None

"""ACTUATED (RULE-BASED) CONTROLLER - OWNER: Sai. STRETCH TASK (optional).

Do this only after the fixed-time controller and the evaluation CLI are merged.
Currently a placeholder that never switches
(see docs/SPEC.md section 5.2 and tests/test_actuated.py).
"""
from __future__ import annotations

from controllers.base import Controller
from sim.constants import MAX_GREEN, MIN_GREEN
from sim.state import State


class ActuatedController(Controller):
    name = "actuated"

    def __init__(self, min_green: int = MIN_GREEN, max_green: int = MAX_GREEN, gap: int = 5):
        self.min_green = min_green
        self.max_green = max_green
        self.gap = gap

    def act(self, state: State) -> int:
        # TODO (Sai, stretch): implement the rules from docs/SPEC.md section 5.2
        return 0

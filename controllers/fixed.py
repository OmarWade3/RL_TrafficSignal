"""FIXED-TIME CONTROLLER - OWNER: Sai.

Currently a placeholder that never switches. Replace the body of `act`
(see docs/SPEC.md section 5.1 and tests/test_fixed.py).
"""
from __future__ import annotations

from controllers.base import Controller
from sim.constants import FIXED_GREEN
from sim.state import State


class FixedTimeController(Controller):
    name = "fixed"

    def __init__(self, green_time: int = FIXED_GREEN):
        self.green_time = green_time

    def act(self, state: State) -> int:
        # TODO (Sai): implement the rule from docs/SPEC.md section 5.1
        return 0

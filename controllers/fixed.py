"""FIXED-TIME CONTROLLER - OWNER: Sai.

Switches phase every `green_time` seconds and ignores everything else
(see docs/SPEC.md section 5.1).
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
        return 1 if state.phase_time >= self.green_time else 0

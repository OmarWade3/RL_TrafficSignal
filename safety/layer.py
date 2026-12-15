"""SAFETY LAYER - OWNER: Najmeldeen.

Currently a placeholder that lets every action through. Implement the real
rules (see docs/SPEC.md section 4 and tests/test_safety.py).
"""
from __future__ import annotations

from sim.constants import MAX_GREEN, MIN_GREEN
from sim.state import State


class SafetyLayer:
    def __init__(self, min_green: int = MIN_GREEN, max_green: int = MAX_GREEN):
        self.min_green = min_green
        self.max_green = max_green

    def filter(self, state: State, action: int):
        """Return (final_action, reason). reason is None when nothing was changed."""
        # TODO (Najmeldeen): implement the rules from docs/SPEC.md section 4
        return action, None

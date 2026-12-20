"""Safety layer: enforces the minimum and maximum green time on every decision.

Owner: Najmeldeen. Rules: docs/SPEC.md section 4.
"""
from __future__ import annotations

from sim.constants import MAX_GREEN, MIN_GREEN
from sim.state import State


class SafetyLayer:
    def __init__(self, min_green: int = MIN_GREEN, max_green: int = MAX_GREEN):
        if not 0 <= min_green < max_green:
            raise ValueError("limits must satisfy 0 <= min_green < max_green")
        self.min_green = min_green
        self.max_green = max_green
        self.blocked_switches = 0
        self.forced_switches = 0

    def filter(self, state: State, action: int) -> tuple[int, str | None]:
        """Return (final_action, reason), counting blocked and forced decisions separately.

        A non-None reason means this decision was overridden. Counters are for the
        lifetime of this layer instance; callers use one instance per episode.
        """
        if action not in (0, 1):
            raise ValueError(f"action must be 0 or 1, got {action!r}")
        if action == 1 and state.phase_time < self.min_green:
            self.blocked_switches += 1
            return 0, f"min_green: switch blocked, phase_time {state.phase_time} < {self.min_green}"
        if action == 0 and state.phase_time >= self.max_green:
            self.forced_switches += 1
            return 1, f"max_green: switch forced, phase_time {state.phase_time} >= {self.max_green}"
        return int(action), None

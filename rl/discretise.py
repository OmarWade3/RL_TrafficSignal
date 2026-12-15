"""STATE DISCRETISATION - OWNER: Omer.

Placeholder. Implement per docs/SPEC.md section 6.1 and tests/test_rl.py.
"""
from __future__ import annotations

from sim.state import State

N_STATES = 96


def discretise(state: State) -> int:
    """Map a State to an integer in range(N_STATES)."""
    ns = state.queues[0] + state.queues[1]
    ew = state.queues[2] + state.queues[3]

    def queue_bin(total: int) -> int:
        if total <= 2:
            return 0
        if total <= 6:
            return 1
        if total <= 12:
            return 2
        return 3

    ns_bin = queue_bin(ns)
    ew_bin = queue_bin(ew)
    time_bin = 0 if state.phase_time < 10 else 1 if state.phase_time <= 30 else 2
    return ((ns_bin * 4 + ew_bin) * 2 + state.phase) * 3 + time_bin

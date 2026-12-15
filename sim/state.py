"""FROZEN FILE (owner: Omer). Do not edit."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class State:
    """What a controller sees at every decision.

    queues      -- (N, S, E, W) number of vehicles waiting on each approach
    phase       -- 0 = N/S green, 1 = E/W green
    phase_time  -- seconds since the last switch (the 3 s clearance counts)
    t           -- simulation second (0 at the start of an episode)
    valid       -- False means "sensor data cannot be trusted" (unused in the PoC)
    """

    queues: tuple
    phase: int
    phase_time: int
    t: int
    valid: bool = True

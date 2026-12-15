"""FROZEN FILE (owner: Omer). Do not edit. Every value is explained in docs/SPEC.md."""
from __future__ import annotations

N_APPROACHES = 4
APPROACH_NAMES = ("N", "S", "E", "W")  # approach index 0, 1, 2, 3

PHASE_NS_GREEN = 0
PHASE_EW_GREEN = 1
# phase -> indices of the approaches that have a green light in that phase
PHASE_APPROACHES = {0: (0, 1), 1: (2, 3)}

ACTION_KEEP = 0
ACTION_SWITCH = 1

EPISODE_LEN = 3600       # seconds in one episode (1 hour)
DECISION_DT = 5          # seconds between two controller decisions
CLEARANCE_TIME = 3       # all-red seconds right after a switch
DISCHARGE_HEADWAY = 2    # a green approach releases at most 1 vehicle every 2 s
QUEUE_CAP = 50           # max vehicles waiting per approach
SWITCH_PENALTY = 2.0     # reward penalty for every executed switch

MIN_GREEN = 10           # safety layer: minimum seconds before a switch is allowed
MAX_GREEN = 60           # safety layer: maximum seconds before a switch is forced
FIXED_GREEN = 30         # fixed-time controller: seconds per phase

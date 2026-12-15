"""PLACEHOLDER SIMULATOR - OWNER: Saleh.

This file only exists so that the other members can write and run their code
before the real simulator is ready. It is NOT a simulation: the numbers it
produces are meaningless. Saleh replaces this whole file (see docs/SPEC.md
section 2 and tests/test_env.py, tests/test_env_golden.py).

When you replace it, delete the line `IS_STUB = True`.
"""
from __future__ import annotations

from sim.constants import (
    DECISION_DT,
    EPISODE_LEN,
    PHASE_APPROACHES,
    SWITCH_PENALTY,
)
from sim.scenarios import get_rates
from sim.state import State


class JunctionEnv:
    IS_STUB = True

    def __init__(self, scenario="normal", seed=0, episode_len=EPISODE_LEN, decision_dt=DECISION_DT):
        get_rates(scenario)  # validates the scenario name
        self.scenario = scenario
        self.episode_len = episode_len
        self.decision_dt = decision_dt
        self._init_seed = seed
        self.reset()

    def reset(self, seed=None):
        self._t = 0
        self._phase = 0
        self._phase_time = 0
        self._queues = [0, 0, 0, 0]
        self._switches = 0
        return self.state

    @property
    def state(self):
        return State(tuple(self._queues), self._phase, self._phase_time, self._t)

    def step(self, action):
        if action not in (0, 1):
            raise ValueError(f"action must be 0 or 1, got {action!r}")
        switched = action == 1
        if switched:
            self._phase = 1 - self._phase
            self._phase_time = 0
            self._switches += 1
        self._t += self.decision_dt
        self._phase_time += self.decision_dt
        for i in range(4):
            self._queues[i] += 1
        for i in PHASE_APPROACHES[self._phase]:
            self._queues[i] = max(0, self._queues[i] - 2)
        reward = -float(sum(self._queues)) - SWITCH_PENALTY * switched
        done = self._t >= self.episode_len
        return self.state, reward, done, {"switched": switched, "served": 0, "dropped": 0}

    def metrics(self):
        return {
            "avg_wait": 0.0, "max_wait": 0.0,
            "max_wait_N": 0.0, "max_wait_S": 0.0, "max_wait_E": 0.0, "max_wait_W": 0.0,
            "throughput": 0, "switches": self._switches, "dropped": 0, "arrived": 0,
        }

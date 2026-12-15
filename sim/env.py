"""Single four-way junction simulator.

One tick is one second. Each approach (N, S, E, W) has a FIFO queue of
arrival times. One call to step() runs decision_dt ticks. In every tick the
arrivals happen first, then the departures (see docs/SPEC.md section 2).
"""
from __future__ import annotations

import random
from collections import deque

from sim.constants import (
    CLEARANCE_TIME,
    DECISION_DT,
    DISCHARGE_HEADWAY,
    EPISODE_LEN,
    N_APPROACHES,
    PHASE_APPROACHES,
    QUEUE_CAP,
    SWITCH_PENALTY,
)
from sim.scenarios import get_rates
from sim.state import State


class JunctionEnv:
    def __init__(self, scenario="normal", seed=0, episode_len=EPISODE_LEN, decision_dt=DECISION_DT):
        self._rates = get_rates(scenario)  # also validates the scenario name
        self.scenario = scenario
        self.episode_len = episode_len
        self.decision_dt = decision_dt
        self._init_seed = seed
        self.reset()

    def reset(self, seed=None):
        used_seed = self._init_seed if seed is None else seed
        self._rng = random.Random(used_seed)
        self._t = 0
        self._phase = 0
        self._phase_time = 0
        self._clearance_left = 0
        self._queues = [deque() for _ in range(N_APPROACHES)]
        self._last_departure = [-DISCHARGE_HEADWAY] * N_APPROACHES
        self._arrived = 0
        self._served = 0
        self._dropped = 0
        self._switches = 0
        self._wait_sum = 0          # total wait of vehicles that already left
        self._max_wait = [0] * N_APPROACHES  # max wait of vehicles that already left
        return self.state

    @property
    def state(self):
        queues = tuple(len(q) for q in self._queues)
        return State(queues, self._phase, self._phase_time, self._t)

    def step(self, action):
        if action not in (0, 1) or isinstance(action, bool):
            raise ValueError(f"action must be 0 or 1, got {action!r}")
        if self._t >= self.episode_len:
            raise RuntimeError("episode is finished, call reset()")

        switched = action == 1
        if switched:
            self._phase = 1 - self._phase
            self._phase_time = 0
            self._clearance_left = CLEARANCE_TIME
            self._switches += 1

        served_before = self._served
        dropped_before = self._dropped
        for _ in range(self.decision_dt):
            self._tick()

        reward = -float(sum(len(q) for q in self._queues)) - SWITCH_PENALTY * (1 if switched else 0)
        done = self._t >= self.episode_len
        info = {
            "switched": switched,
            "served": self._served - served_before,
            "dropped": self._dropped - dropped_before,
        }
        return self.state, reward, done, info

    def _tick(self):
        # 1. arrivals: always four draws, in the order N, S, E, W
        draws = [self._rng.random() for _ in range(N_APPROACHES)]
        for i in range(N_APPROACHES):
            if draws[i] < self._rates[i] / 3600.0:
                self._arrived += 1
                if len(self._queues[i]) < QUEUE_CAP:
                    self._queues[i].append(self._t)
                else:
                    self._dropped += 1

        # 2. departures
        if self._clearance_left > 0:
            self._clearance_left -= 1
        else:
            for i in PHASE_APPROACHES[self._phase]:
                if self._queues[i] and self._t - self._last_departure[i] >= DISCHARGE_HEADWAY:
                    arrival = self._queues[i].popleft()
                    wait = self._t - arrival
                    self._last_departure[i] = self._t
                    self._served += 1
                    self._wait_sum += wait
                    if wait > self._max_wait[i]:
                        self._max_wait[i] = wait

        # 3. time
        self._phase_time += 1
        self._t += 1

    def metrics(self):
        total_wait = self._wait_sum
        waiting = 0
        max_wait = list(self._max_wait)
        for i, q in enumerate(self._queues):
            for arrival in q:
                w = self._t - arrival
                total_wait += w
                if w > max_wait[i]:
                    max_wait[i] = w
            waiting += len(q)
        entered = self._served + waiting
        return {
            "avg_wait": total_wait / entered if entered else 0.0,
            "max_wait": max(max_wait),
            "max_wait_N": max_wait[0],
            "max_wait_S": max_wait[1],
            "max_wait_E": max_wait[2],
            "max_wait_W": max_wait[3],
            "throughput": self._served,
            "switches": self._switches,
            "dropped": self._dropped,
            "arrived": self._arrived,
        }

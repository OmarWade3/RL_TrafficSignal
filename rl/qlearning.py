"""TABULAR Q-LEARNING AGENT - OWNER: Omer.

Placeholder. Implement per docs/SPEC.md section 6.2 and tests/test_rl.py.
"""
from __future__ import annotations

import numpy as np
import random

from controllers.base import Controller
from rl.discretise import N_STATES, discretise
from sim.state import State


class QLearningController(Controller):
    name = "qlearning"

    def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.05,
                 epsilon_decay=0.98, seed=0, training=False):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.training = training
        self.q = np.zeros((N_STATES, 2))
        self._rng = random.Random(seed)

    def act(self, state: State) -> int:
        if self.training and self._rng.random() < self.epsilon:
            return self._rng.randrange(2)
        state_index = discretise(state)
        return int(self.q[state_index, 1] > self.q[state_index, 0])

    def update(self, s: int, a: int, r: float, s2: int, done: bool) -> None:
        target = r if done else r + self.gamma * float(np.max(self.q[s2]))
        self.q[s, a] += self.alpha * (target - self.q[s, a])

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path) -> None:
        np.save(path, self.q)

    @classmethod
    def load(cls, path) -> "QLearningController":
        q = np.load(path)
        if q.shape != (N_STATES, 2):
            raise ValueError(f"Q-table must have shape ({N_STATES}, 2), got {q.shape}")
        controller = cls(epsilon=0.0, training=False)
        controller.q = q
        return controller

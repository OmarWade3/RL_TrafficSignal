"""TABULAR Q-LEARNING AGENT - OWNER: Omer.

Placeholder. Implement per docs/SPEC.md section 6.2 and tests/test_rl.py.
"""
from __future__ import annotations

import numpy as np

from controllers.base import Controller
from rl.discretise import N_STATES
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

    def act(self, state: State) -> int:
        # TODO (Omer)
        return 0

    def update(self, s: int, a: int, r: float, s2: int, done: bool) -> None:
        # TODO (Omer)
        return None

    def decay_epsilon(self) -> None:
        # TODO (Omer)
        return None

    def save(self, path) -> None:
        # TODO (Omer)
        return None

    @classmethod
    def load(cls, path) -> "QLearningController":
        # TODO (Omer)
        return cls()

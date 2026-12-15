"""FROZEN FILE (owner: Omer). Do not edit."""
from __future__ import annotations

from abc import ABC, abstractmethod

from sim.state import State


class Controller(ABC):
    """Every controller (fixed, actuated, Q-learning, later fuzzy/DQN) implements this."""

    name: str = "base"

    def reset(self) -> None:
        """Called once at the start of every episode. Default: do nothing."""
        return None

    @abstractmethod
    def act(self, state: State) -> int:
        """Return 0 (keep the current phase) or 1 (switch phase)."""

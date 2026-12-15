"""EVALUATION COMMAND LINE - OWNER: Sai.

Usage (see docs/SPEC.md section 7.1):
    python -m eval.run --controller fixed --scenario all --seeds 0-2 --out results/baseline.csv

Placeholder. Implement per docs/SPEC.md and tests/test_eval.py.
"""
from __future__ import annotations


def parse_seeds(text: str) -> list:
    """'0-2' -> [0, 1, 2];  '0,2,5' -> [0, 2, 5];  '3' -> [3].  Bad input -> ValueError."""
    # TODO (Sai)
    raise NotImplementedError


def make_controller(name: str, qtable=None):
    """Return a controller instance for 'fixed', 'actuated' or 'qlearning'."""
    # TODO (Sai)
    raise NotImplementedError


def main(argv=None) -> int:
    # TODO (Sai)
    raise NotImplementedError("eval.run is not implemented yet (owner: Sai)")


if __name__ == "__main__":
    raise SystemExit(main())

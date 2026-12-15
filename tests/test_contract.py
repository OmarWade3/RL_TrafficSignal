"""Checks that the FROZEN contract files are intact. These pass from the start and must
keep passing. If one of them fails, you changed a frozen file: undo your change."""
import dataclasses

import pytest

from controllers.base import Controller
from eval.runner import CSV_COLUMNS, METRIC_KEYS, SUMMARY_COLUMNS
from sim import constants as c
from sim.scenarios import SCENARIOS, get_rates
from sim.state import State


def test_constants_have_the_agreed_values():
    assert (c.EPISODE_LEN, c.DECISION_DT, c.CLEARANCE_TIME) == (3600, 5, 3)
    assert (c.DISCHARGE_HEADWAY, c.QUEUE_CAP, c.SWITCH_PENALTY) == (2, 50, 2.0)
    assert (c.MIN_GREEN, c.MAX_GREEN, c.FIXED_GREEN) == (10, 60, 30)
    assert c.APPROACH_NAMES == ("N", "S", "E", "W")
    assert c.PHASE_APPROACHES == {0: (0, 1), 1: (2, 3)}
    assert (c.ACTION_KEEP, c.ACTION_SWITCH) == (0, 1)


def test_scenarios():
    assert set(SCENARIOS) == {"normal", "asymmetric"}
    assert get_rates("normal") == (350, 350, 350, 350)
    assert get_rates("asymmetric") == (700, 700, 150, 150)
    with pytest.raises(KeyError):
        get_rates("rush")


def test_state_is_frozen_and_has_defaults():
    s = State(queues=(1, 2, 3, 4), phase=0, phase_time=5, t=10)
    assert s.valid is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.phase = 1


def test_controller_is_abstract():
    with pytest.raises(TypeError):
        Controller()


def test_runner_column_lists():
    assert METRIC_KEYS == [
        "avg_wait", "max_wait", "max_wait_N", "max_wait_S", "max_wait_E", "max_wait_W",
        "throughput", "switches", "dropped", "arrived",
    ]
    assert CSV_COLUMNS == ["controller", "scenario", "seed"] + METRIC_KEYS + ["safety_overrides"]
    assert len(SUMMARY_COLUMNS) == 3 + 2 * 11
    assert SUMMARY_COLUMNS[:5] == ["controller", "scenario", "n_seeds", "avg_wait_mean", "avg_wait_std"]

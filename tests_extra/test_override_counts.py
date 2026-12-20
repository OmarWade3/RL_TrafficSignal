from controllers.base import Controller
from eval.runner import run_episode
from safety.layer import SafetyLayer
from sim.env import JunctionEnv
from sim.state import State


def state(phase_time):
    return State(queues=(0, 0, 0, 0), phase=0, phase_time=phase_time, t=phase_time)


def test_safety_layer_separates_min_green_blocks_and_max_green_forces():
    safety = SafetyLayer()

    assert safety.filter(state(5), 1)[0] == 0
    assert safety.filter(state(60), 0)[0] == 1
    assert safety.filter(state(10), 1) == (1, None)

    assert safety.blocked_switches == 1
    assert safety.forced_switches == 1


def test_episode_total_is_the_sum_of_blocked_and_forced_counts():
    class EarlySwitcher(Controller):
        name = "early-switcher"

        def act(self, current):
            return 1 if current.phase_time < 10 else 0

    safety = SafetyLayer()
    result = run_episode(
        JunctionEnv("normal", episode_len=70, decision_dt=5),
        EarlySwitcher(),
        safety=safety,
        seed=3000,
    )

    assert safety.blocked_switches == 3
    assert safety.forced_switches == 1
    assert result.safety_overrides == safety.blocked_switches + safety.forced_switches

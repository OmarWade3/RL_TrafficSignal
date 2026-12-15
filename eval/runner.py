"""FROZEN FILE (owner: Omer). Do not edit.

The ONE episode loop used by everybody (evaluation, plots, training).
Never write your own loop: call run_episode().
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Keys returned by JunctionEnv.metrics(), in this order.
METRIC_KEYS = [
    "avg_wait", "max_wait", "max_wait_N", "max_wait_S", "max_wait_E", "max_wait_W",
    "throughput", "switches", "dropped", "arrived",
]
# Columns of the per-episode CSV written by eval.run.
CSV_COLUMNS = ["controller", "scenario", "seed"] + METRIC_KEYS + ["safety_overrides"]
# Metrics summarised (mean and std over seeds) in the summary CSV.
SUMMARY_KEYS = METRIC_KEYS + ["safety_overrides"]
SUMMARY_COLUMNS = ["controller", "scenario", "n_seeds"] + [
    f"{key}_{stat}" for key in SUMMARY_KEYS for stat in ("mean", "std")
]


@dataclass
class EpisodeResult:
    metrics: dict
    safety_overrides: int
    total_reward: float
    history: list = field(default_factory=list)  # filled only when record=True


def run_episode(env, controller, safety=None, seed=None, record=False, on_step=None):
    """Run one full episode and return an EpisodeResult.

    env         -- a JunctionEnv
    controller  -- any Controller
    safety      -- a SafetyLayer, or None to run without safety
    seed        -- passed to env.reset(seed); None = the env's own seed
    record      -- True: keep one history dict per decision (used for plots)
    on_step     -- optional callback called after every env step as
                   on_step(state, requested, final, reward, next_state, done)
                   (used by Q-learning to learn)

    history dict keys: t, queues (list), phase, phase_time,
                       requested, final, reason, reward
    """
    state = env.reset(seed)
    controller.reset()
    done = False
    overrides = 0
    total_reward = 0.0
    history = []
    while not done:
        requested = controller.act(state)
        final, reason = requested, None
        if safety is not None:
            final, reason = safety.filter(state, requested)
        if reason is not None:
            overrides += 1
        next_state, reward, done, _info = env.step(final)
        total_reward += reward
        if record:
            history.append({
                "t": state.t, "queues": list(state.queues), "phase": state.phase,
                "phase_time": state.phase_time, "requested": requested,
                "final": final, "reason": reason, "reward": reward,
            })
        if on_step is not None:
            on_step(state, requested, final, reward, next_state, done)
        state = next_state
    return EpisodeResult(env.metrics(), overrides, total_reward, history)

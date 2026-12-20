from pathlib import Path

from rl import run_v02_experiment as experiment


def test_differently_trained_agents_have_distinct_qtable_paths():
    table_names = [table_name for _, _, table_name in experiment.AGENT_RUNS]

    assert table_names == [
        "qtable_normal.npy",
        "qtable_asymmetric.npy",
        "qtable_mixed.npy",
    ]
    assert len(set(table_names)) == len(table_names)


def test_evaluation_passes_each_agents_own_qtable(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(experiment, "RESULTS", tmp_path)
    monkeypatch.setattr(
        experiment,
        "call_module",
        lambda module, args: captured.append((module, args)),
    )

    for label, _, table_name in experiment.AGENT_RUNS:
        table_path = tmp_path / table_name
        experiment.evaluate(label, table_path)

    paths = []
    for module, args in captured:
        assert module == "eval.run"
        paths.append(Path(args[args.index("--qtable") + 1]))

    assert paths == [tmp_path / name for _, _, name in experiment.AGENT_RUNS]
    assert len(set(paths)) == len(paths)

# Multi-scenario Q-learning comparison

From the repository root, install requirements using the main README and run:

```powershell
python -m rl.run_v02_experiment
```

This trains three agents for 200 episodes with environment seeds 1000–1199, evaluates them and fixed-time on validation seeds 2000–2009 and test seeds 3000–3029, then writes the tables and chart in this directory. The mixed agent trains on normal demand in even episodes and asymmetric demand in odd episodes.

Add `--with-penalty-sensitivity` to the first command to run the optional penalty study at the same time. After the base experiment exists, run `python -m rl.run_v02_experiment --penalty-only` to run only that study. The extra penalty shapes only the Q-learning update reward for executed switches; the simulator reward and reported episode reward remain unchanged.

`comparison.csv` contains test-set means and sample standard deviations. `avg_wait_diff_vs_fixed_mean` is the paired agent-minus-fixed difference over matching seeds, so positive values mean higher wait than fixed-time. `n_seeds_worse_vs_fixed` counts positive paired differences. The override sidecars split total overrides into min-green blocks and max-green forced switches.

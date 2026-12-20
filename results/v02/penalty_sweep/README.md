# Mixed-agent penalty sweep

Each penalty (0, 20, 50, 75, 100, 150) was trained for 200 episodes with three independent Q-learning RNG seeds (0, 1, 2). Environment training seed bases were 1000, 1200, and 1400, respectively. All settings were evaluated on validation seeds 2000-2009 in both scenarios. Selection used the equally weighted mean of normal and asymmetric validation avg_wait means. Only the selected penalty was evaluated on test seeds 3000-3029, once for each of the three trained tables.

The training-only penalty is subtracted from the Q-learning update reward when a switch is executed after safety filtering. Simulator rewards are unchanged. See `validation_ranking.csv`, `selected_penalty.csv`, and `test_selected_summary.csv`.

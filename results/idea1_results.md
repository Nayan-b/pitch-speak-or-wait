# Idea 1: speak-or-wait policies on PITCH replay (embedding relevance only)

Relevance: all-MiniLM-L6-v2 cosine between the candidate message and the last 3 turns. All policies are causal except the hindsight row. Hyperparameters tuned on training conversations only (5-fold CV grouped by conversation, objective = Anyone's Window). Main table: fold split seed 0. Accuracy denominators are all 384 items (silent = miss); premature, late, drift and position are over items where the policy fired.

| Policy | Ideal turn % [95% CI] | Anyone's window % [95% CI] | Unanimous window % | Premature % | Late % | Drift (turns) | Silent % | Position % |
|---|---|---|---|---|---|---|---|---|
| Paper: LLM replay (15 models, Table 3 row A) | 19.0 | 50.5 | 24.2 | 46.4 | 1.0 | -11.1 | n/r | 26.9 |
| Paper: lay humans replay | 23.7 | 53.7 | 33.2 | 39.7 | n/r | -8.69 | n/r | n/r |
| Random turn (exact expectation, ours) | 3.7 | 25.5 | 7.6 | | | | 0 | |
| naive (first turn above threshold) | 18.0 [14.6, 21.6] | 47.9 [42.7, 52.9] | 28.0 | 36.5 | 1.7 | -6.72 | 22.1 | 32.9 |
| warmup (naive, not before turn m) | 18.2 [14.3, 21.9] | 52.3 [46.9, 57.3] | 30.4 | 26.9 | 4.4 | -3.84 | 23.4 | 40.2 |
| trend (high and no longer rising) | 6.2 [3.9, 8.6] | 43.5 [38.5, 48.4] | 19.9 | 40.8 | 6.2 | -7.93 | 16.4 | 32.9 |
| peak-or-budget (wait for peak, max B turns) | 8.9 [6.0, 11.7] | 47.9 [43.0, 52.9] | 23.6 | 33.9 | 4.6 | -6.73 | 20.8 | 34.1 |
| fixed delay (fire B turns after crossing) | 8.9 [6.0, 11.7] | 47.9 [43.0, 52.9] | 23.6 | 33.9 | 4.6 | -6.73 | 20.8 | 34.1 |
| content-blind fixed turn T | 4.2 [2.3, 6.0] | 26.3 [22.1, 30.5] | 7.4 | 42.7 | 28.4 | -9.35 | 0.0 | 43.2 |
| learned speak-or-wait (hazard) | 17.7 [13.8, 21.4] | 51.3 [46.1, 56.0] | 29.4 | 29.9 | 6.1 | -5.06 | 19.0 | 41.8 |
| hindsight argmax relevance (NOT causal, Pick analogue) | 25.0 [21.1, 29.2] | 70.8 [66.4, 75.0] | 42.6 | 15.4 | 13.5 | -0.61 | 0.0 | 48.8 |

n/r = not reported in the paper. The paper rows use the paper's own scoring; ours use pitch_metrics.py.

## Chosen hyperparameters per fold (seed 0)

- naive (first turn above threshold): [(0.5,), (0.5,), (0.5,), (0.5,), (0.5,)]
- warmup (naive, not before turn m): [(0.5, 8), (0.5, 8), (0.5, 8), (0.5, 8), (0.475, 8)]
- trend (high and no longer rising): [(0.4, 1.0, -0.02), (0.4, 1.0, -0.02), (0.4, 1.0, 0.0), (0.4, 1.0, -0.02), (0.4, 1.0, -0.02)]
- peak-or-budget (wait for peak, max B turns): [(0.475, 0.02, 1), (0.5, 0.02, 1), (0.5, 0.02, 1), (0.5, 0.02, 1), (0.5, 0.02, 1)]
- fixed delay (fire B turns after crossing): [(0.475, 1), (0.5, 1), (0.5, 1), (0.5, 1), (0.5, 1)]
- content-blind fixed turn T: [(24,), (18,), (27,), (18,), (24,)]
- learned speak-or-wait (hazard): [(0.3, 1.0), (0.5, 0.0), (0.3, 1.0), (0.2, 1.5), (0.45, 1.0)]

## Paired bootstrap: each policy minus naive (seed 0, 2000 resamples of items)

| Policy | Delta window (pp) 95% CI | Delta ideal (pp) 95% CI | Delta premature (pp) 95% CI |
|---|---|---|---|
| warmup (naive, not before turn m) | +4.4 [+1.3, +7.6] | +0.3 [-2.1, +2.6] | -9.6 [-13.4, -5.7] |
| trend (high and no longer rising) | -4.4 [-9.4, +0.8] | -11.7 [-16.1, -7.3] | +4.4 [-0.2, +9.2] |
| peak-or-budget (wait for peak, max B turns) | +0.0 [-2.9, +2.9] | -9.1 [-13.8, -4.7] | -2.6 [-5.4, +0.2] |
| fixed delay (fire B turns after crossing) | +0.0 [-2.9, +2.9] | -9.1 [-13.8, -4.7] | -2.6 [-5.4, +0.2] |
| content-blind fixed turn T | -21.6 [-28.1, -15.1] | -13.8 [-18.0, -9.4] | +6.3 [-0.9, +13.5] |
| learned speak-or-wait (hazard) | +3.4 [-0.5, +7.3] | -0.3 [-4.2, +3.6] | -6.6 [-10.6, -2.4] |

## Robustness: 5 different fold splits (mean, min to max)

| Policy | Ideal % | Window % | Premature % | Drift |
|---|---|---|---|---|
| naive (first turn above threshold) | 18.0 (18.0 to 18.0) | 47.9 (47.9 to 47.9) | 36.5 (36.5 to 36.5) | -6.72 (-6.72 to -6.72) |
| warmup (naive, not before turn m) | 18.1 (17.4 to 18.2) | 52.4 (52.1 to 53.1) | 26.6 (25.3 to 27.1) | -4.06 (-4.18 to -3.84) |
| trend (high and no longer rising) | 6.1 (6.0 to 6.2) | 42.6 (41.1 to 43.5) | 42.3 (40.8 to 45.4) | -8.72 (-9.96 to -7.93) |
| peak-or-budget (wait for peak, max B turns) | 9.0 (7.8 to 9.6) | 47.7 (45.8 to 49.0) | 33.4 (31.4 to 35.2) | -6.21 (-6.73 to -5.88) |
| fixed delay (fire B turns after crossing) | 9.2 (8.9 to 9.6) | 48.1 (47.9 to 49.0) | 33.2 (31.4 to 34.0) | -6.22 (-6.73 to -5.88) |
| content-blind fixed turn T | 3.9 (3.4 to 4.4) | 27.6 (24.7 to 29.9) | 41.9 (38.8 to 45.8) | -9.05 (-9.94 to -8.39) |
| learned speak-or-wait (hazard) | 18.2 (17.7 to 19.3) | 51.0 (50.0 to 51.6) | 30.8 (29.4 to 33.4) | -4.89 (-5.87 to -4.27) |

## Naive policy at fixed thresholds (no tuning, all 384 items)

| Threshold | Ideal % | Window % | Premature % | Silent % | Drift | Position % |
|---|---|---|---|---|---|---|
| 0.2 | 3.1 | 12.8 | 86.4 | 0.3 | -25.07 | 7.3 |
| 0.3 | 6.5 | 22.4 | 77.1 | 1.0 | -20.95 | 12.5 |
| 0.4 | 10.4 | 34.9 | 62.3 | 3.4 | -14.33 | 21.9 |
| 0.5 | 18.0 | 47.9 | 36.5 | 22.1 | -6.72 | 32.9 |
| 0.6 | 12.0 | 30.2 | 21.2 | 58.3 | -2.93 | 40.3 |

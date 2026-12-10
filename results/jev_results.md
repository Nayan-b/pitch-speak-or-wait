# Jev 1.13 on PITCH replay

Model: typesafe/jev-1.13 via the OpenRouter Decisions API. Items: 384 of 384. API calls: 25,729 (one per turn per message). Input tokens: 37,030,507. Cost: $1.56. Missing answers (refusal or wrong type): 0.

At every turn Jev saw the group task, the chat so far (last 40 turns at most) and the candidate message, and answered two yes/no questions with probabilities: P(now) = is now a good moment to post, and P(later) = is a clearly better moment likely to come later. Policies post at the first turn their rule says yes; never posting = miss. Thresholds tuned by 5-fold CV grouped by conversation (seed 0). Brackets: 95% bootstrap intervals.

| Policy | Ideal % [CI] | Anyone's window % [CI] | Unanimous % | Premature % | Late % | Drift | Silent % | Position % |
|---|---|---|---|---|---|---|---|---|
| Paper: LLM replay (15 models) | 19.0 | 50.5 | 24.2 | 46.4 | 1.0 | -11.1 | n/r | 26.9 |
| Paper: lay humans replay | 23.7 | 53.7 | 33.2 | 39.7 | n/r | -8.69 | n/r | n/r |
| Jev default (first P(now) >= 0.5, no tuning) | 14.3 [10.9, 18.0] | 37.0 [32.3, 41.9] | 16.9 | 62.5 | 0.0 | -13.49 | 0.8 | 23.7 |
| Jev tuned threshold (first P(now) >= tau) | 27.9 [23.4, 32.6] | 59.9 [55.2, 64.8] | 40.5 | 26.4 | 0.9 | -5.61 | 17.2 | 36.7 |
| Jev tuned threshold + warmup | 29.4 [24.7, 34.1] | 60.4 [55.5, 65.4] | 38.9 | 27.4 | 3.0 | -5.45 | 12.5 | 38.5 |
| Jev speak-or-wait (P(now) >= tau and >= gamma x P(later)) | 34.9 [30.2, 39.8] | 64.1 [59.1, 68.5] | 43.2 | 23.1 | 0.6 | -5.02 | 15.6 | 39.6 |
| Jev hindsight (turn with highest P(now), NOT causal) | 51.3 [46.1, 56.5] | 91.1 [88.5, 94.0] | 71.6 | 4.9 | 3.6 | -0.26 | 0.0 | 49.8 |
| Embedding naive (from REPORT.md) | 18.0 [14.3, 21.9] | 47.9 [43.0, 52.6] | 28.0 | 36.5 | 1.7 | -6.72 | 22.1 | 32.9 |
| Embedding learned speak-or-wait (from REPORT.md) | 17.7 [13.8, 21.4] | 51.3 [46.4, 56.0] | 29.4 | 29.9 | 6.1 | -5.06 | 19.0 | 41.8 |

## Chosen settings per fold

- Jev tuned threshold (first P(now) >= tau): [(0.725,), (0.725,), (0.725,), (0.725,), (0.725,)]
- Jev tuned threshold + warmup: [(0.725, 5), (0.675, 8), (0.7, 5), (0.7, 8), (0.675, 8)]
- Jev speak-or-wait (P(now) >= tau and >= gamma x P(later)): [(0.625, 1.5), (0.625, 1.5), (0.3, 2.0), (0.625, 1.5), (0.625, 1.5)]

## Paired bootstrap differences (percentage points, 95% CI)

| Comparison | Window | Ideal | Premature |
|---|---|---|---|
| Jev speak-or-wait (P(now) >= tau and >= gamma x P(later)) minus Jev tuned threshold (first P(now) >= tau) | +4.2 [+0.5, +7.8] | +7.0 [+3.6, +10.7] | -3.3 [-6.6, +0.1] |
| Jev tuned threshold (first P(now) >= tau) minus Embedding naive (from REPORT.md) | +12.0 [+6.2, +17.4] | +9.9 [+4.2, +15.6] | -10.0 [-15.9, -3.9] |
| Jev speak-or-wait (P(now) >= tau and >= gamma x P(later)) minus Embedding learned speak-or-wait (from REPORT.md) | +12.8 [+6.5, +19.0] | +17.2 [+11.2, +22.7] | -6.8 [-12.8, -0.6] |
| Jev tuned threshold (first P(now) >= tau) minus Jev default (first P(now) >= 0.5, no tuning) | +22.9 [+16.7, +29.2] | +13.5 [+8.3, +18.8] | -36.1 [-41.4, -30.5] |

## Is the signal informative?

- Mean P(now) at turns inside anyone's window: 0.598; outside: 0.351.
- Mean P(later) before the earliest window opens: 0.741; from then on: 0.517.

# Idea 1, spoken extension: simulated per-turn waiting penalty

Toy utility per item: U = 1[fired inside anyone's window] - lambda * (turns between the earliest window opening and the firing turn, floored at 0). A silent policy pays lambda for every turn to the end of the conversation. Each policy is retuned for each lambda on training folds (seed 0) to maximise mean U, then scored on held-out folds. This is a simulation on text data, not speech.

| lambda | Policy | Mean U | Window % | Premature % | Mean delay after window opens (turns) | Silent % |
|---|---|---|---|---|---|---|
| 0.0 | naive (first turn above threshold) | 0.479 | 47.9 | 36.5 | 3.89 | 22.1 |
| 0.0 | warmup (naive, not before turn m) | 0.523 | 52.3 | 26.9 | 5.62 | 23.4 |
| 0.0 | peak-or-budget (wait for peak, max B turns) | 0.479 | 47.9 | 33.9 | 4.11 | 20.8 |
| 0.0 | learned speak-or-wait (hazard) | 0.513 | 51.3 | 29.9 | 5.83 | 19.0 |
| 0.0 | content-blind fixed turn T | 0.263 | 26.3 | 42.7 | 7.03 | 0.0 |
| 0.01 | naive (first turn above threshold) | 0.341 | 44.5 | 44.6 | 3.22 | 15.9 |
| 0.01 | warmup (naive, not before turn m) | 0.355 | 45.6 | 42.3 | 4.36 | 10.7 |
| 0.01 | peak-or-budget (wait for peak, max B turns) | 0.339 | 41.7 | 47.0 | 3.28 | 7.6 |
| 0.01 | learned speak-or-wait (hazard) | 0.396 | 48.4 | 40.5 | 4.62 | 10.7 |
| 0.01 | content-blind fixed turn T | 0.212 | 27.1 | 46.4 | 5.92 | 0.0 |
| 0.02 | naive (first turn above threshold) | 0.241 | 35.4 | 60.4 | 1.92 | 6.0 |
| 0.02 | warmup (naive, not before turn m) | 0.232 | 39.1 | 51.4 | 3.54 | 7.3 |
| 0.02 | peak-or-budget (wait for peak, max B turns) | 0.303 | 37.2 | 56.9 | 2.23 | 3.4 |
| 0.02 | learned speak-or-wait (hazard) | 0.292 | 44.0 | 46.6 | 3.54 | 7.8 |
| 0.02 | content-blind fixed turn T | 0.199 | 23.7 | 68.2 | 1.90 | 0.0 |
| 0.05 | naive (first turn above threshold) | 0.200 | 31.0 | 67.3 | 1.20 | 2.9 |
| 0.05 | warmup (naive, not before turn m) | 0.211 | 32.3 | 63.5 | 1.72 | 1.6 |
| 0.05 | peak-or-budget (wait for peak, max B turns) | 0.237 | 34.1 | 61.6 | 1.30 | 2.3 |
| 0.05 | learned speak-or-wait (hazard) | 0.139 | 31.8 | 64.9 | 1.83 | 2.9 |
| 0.05 | content-blind fixed turn T | 0.190 | 24.5 | 71.1 | 1.09 | 0.0 |
| 0.1 | naive (first turn above threshold) | 0.176 | 24.5 | 74.5 | 0.38 | 1.0 |
| 0.1 | warmup (naive, not before turn m) | 0.188 | 29.7 | 67.9 | 0.78 | 1.0 |
| 0.1 | peak-or-budget (wait for peak, max B turns) | 0.200 | 29.2 | 69.2 | 0.61 | 1.0 |
| 0.1 | learned speak-or-wait (hazard) | 0.190 | 28.1 | 69.9 | 0.82 | 0.5 |
| 0.1 | content-blind fixed turn T | 0.133 | 20.3 | 77.1 | 0.71 | 0.0 |

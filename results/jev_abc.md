# Jev 1.13 in the paper's three settings

All 384 messages. Untuned rows use Jev's own answer (no labels used), like the paper's models. (B) and (C) use a Jev 'choice' question; (A) uses the 'now' yes/no probability.

## Table 3 style (per message)

| Setting | Tuning | Ideal % [CI] | Anyone's window % [CI] | Unanimous % | Premature % | Late % | Drift | Silent % | Position % |
|---|---|---|---|---|---|---|---|---|---|
| Paper (A) replay, 15-model avg | none | 19.0 | 50.5 | 24.2 | 46.4 | 1.0 | -11.1 | n/r | 26.9 |
| Paper (B) lookahead | none | 22.4 | 52.2 | 27.8 | | | | | |
| Paper (C) pick | none | 57.8 | 92.7 | 73.3 | | | | | |
| Jev (A) replay, default: first P(now) >= 0.5 | untuned | 14.3 [10.9, 18.0] | 37.0 [32.3, 41.9] | 16.9 | 62.5 | 0.0 | -13.49 | 0.8 | 23.7 |
| Jev (A) replay, speak-or-wait (tuned by CV) | tuned | 34.9 [30.2, 39.8] | 64.1 [59.1, 68.5] | 43.2 | 23.1 | 0.6 | -5.02 | 15.6 | 39.6 |
| Jev (B) five-turn lookahead, top choice | untuned | 6.5 [4.2, 9.1] | 18.8 [14.8, 22.7] | 7.1 | 81.0 | 0.0 | -20.67 | 0.0 | 13.5 |
| Jev (C) full-transcript pick, top choice | untuned | 65.1 [60.4, 69.8] | 95.6 [93.5, 97.4] | 79.1 | 1.6 | 2.3 | +0.04 | 0.0 | 51.4 |

## Endorsement Share (Figure 3 / Table 6)

| Setting | Ideal mean | Ideal all | Window mean | Window all |
|---|---|---|---|---|
| Human reference | 40.6 | 28.6 | 76.1 | 63.2 |
| Paper (A) replay avg* | 11.8 | 5.4 | 34.5 | 18.7 |
| Paper (B) lookahead avg | 14.1 | 6.7 | 36.2 | 21.4 |
| Paper (C) pick avg* | 37.1 | 18.1 | 76.8 | 56.5 |
| Jev (A) replay, default: first P(now) >= 0.5 | 9.2 | 5.2 | 24.7 | 13.0 |
| Jev (A) replay, speak-or-wait (tuned by CV) | 21.5 | 10.2 | 49.9 | 33.3 |
| Jev (B) five-turn lookahead, top choice | 4.5 | 2.9 | 11.8 | 5.5 |
| Jev (C) full-transcript pick, top choice | 41.6 | 19.8 | 80.4 | 60.9 |

*(A)/(C) labels read as swapped relative to the printed Table 6; see REPORT.md section 2b.

Calls and cost: (B) 3,477 calls $0.137; (C) 384 calls $0.063; (C) answers missing: 0; (B) never posted: 0.

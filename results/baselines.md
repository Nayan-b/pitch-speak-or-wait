# Baselines reproduced on the public PITCH data

Items: 384, conversations: 35, items with Unanimous Window defined: 296 (paper: 296)

## Random turn policy (uniform over turns 1..n)

| Metric | Paper | Ours, exact expectation | Ours, 1000 random seeds mean (sd) |
|---|---|---|---|
| ideal | 3.7% | 3.7% | 3.7% (0.9) |
| window | 25.5% | 25.5% | 25.5% (1.9) |
| unan | 7.6% | 7.6% | 7.6% (1.5) |
| premature | not reported | n/a | 36.4% (2.0) |
| late | not reported | n/a | 36.0% (2.0) |
| pos | not reported | n/a | 51.0% (1.5) |
| drift (turns) | not reported | n/a | +0.96 (1.07) |

## Lay human replay baseline (data/human-baseline-data.csv)

Rows: 330 (300 placed, 30 marked not relevant). The paper does not say how 'not relevant' is scored, so both denominators are shown.

| Metric | Paper | Ours, placed rows, default defs | Ours, placed rows, variant defs (span window, unanimous ignores DNS) | Ours, all rows (not relevant = miss), default defs |
|---|---|---|---|---|
| ideal | 23.7% | 23.7% | 23.7% | 21.5% |
| window | 53.7% | 53.0% | 53.7% | 48.2% |
| unan | 33.2% | 32.8% | 33.2% | 29.5% |
| premature | 39.7% | 39.7% | 39.7% | 39.7% |
| drift (turns) | -8.69 | -8.69 | -8.69 | -8.69 |
| late | not reported | 6.7% | 6.7% | 6.7% |
| position | not reported | 35.0% | 35.0% | 35.0% |

Note: the default definitions reproduce Table 3's random baseline exactly, while the paper's human-baseline numbers are reproduced exactly only with the variant definitions. Under the variant definitions the random policy would score 27.7% window and 7.5% unanimous, not 25.5% / 7.6%. So the paper appears to use slightly different window definitions in the two analyses (our inference, not stated in the paper).

## Where participants place messages (paper: 49.3% of the way in)

- Mean best_turn / n_turns over all 1047 individual placements (construction, cross-annotation and deliberation rows): 50.3%
- Mean over ground_truth.accepted_best_turns (728 turns): 50.6%

# Endorsement Share (paper's participant-level metric)

Share of the message's annotators (do-not-surface annotators included as non-endorsers) whose ideal turn / acceptable window contains the predicted turn. 'mean' = average over the 384 messages; 'all' = % of messages where every annotator endorses. Never posting = 0.

| Row | Ideal mean | Ideal all | Window mean | Window all |
|---|---|---|---|---|
| Human reference, ours (leave-one-out, 1047 placements) | 40.6 | 28.6 | 76.1 | 63.2 |
| Human reference, paper Table 6 (after deliberation) | 40.6 | 28.6 | 76.1 | 63.2 |
| Paper (A) replay, model average* | 11.8 | 5.4 | 34.5 | 18.7 |
| Paper (B) five-turn lookahead, model average* | 14.1 | 6.7 | 36.2 | 21.4 |
| Paper (C) full-transcript pick, model average* | 37.1 | 18.1 | 76.8 | 56.5 |
| Random turn (exact expectation, ours) | 1.9 | 0.6 | 14.6 | 5.8 |
| Embedding naive (first turn above threshold) | 10.1 | 3.9 | 35.7 | 21.6 |
| Embedding warmup (naive, not before turn m) | 10.2 | 3.4 | 38.7 | 23.4 |
| Embedding learned speak-or-wait (hazard) | 10.1 | 3.9 | 37.7 | 22.7 |
| Embedding hindsight argmax (NOT causal) | 14.6 | 6.5 | 52.9 | 32.8 |
| Jev default (P(now) >= 0.5) | 9.2 | 5.2 | 24.7 | 13.0 |
| Jev tuned threshold (first P(now) >= tau) | 17.3 | 7.6 | 46.4 | 31.2 |
| Jev tuned threshold + warmup | 18.3 | 8.3 | 45.3 | 29.9 |
| Jev speak-or-wait (P(now) >= tau and >= gamma x P(later)) | 21.5 | 10.2 | 49.9 | 33.3 |
| Jev hindsight (highest P(now), NOT causal) | 32.1 | 15.6 | 74.7 | 55.2 |

*Paper rows: Table 6 as printed labels (A) 37.1/18.1/76.8/56.5 and (C) 11.8/5.4/34.5/18.7. Figure 3 bars, the Figure 3 caption ('pick reaches the human line') and Section 6 ('Under replay, model placements receive 34.5% endorsement versus 76.1%') all indicate the (A) and (C) labels are swapped in the printed table, so they are shown swapped here. This is my reading; worth confirming with the authors.

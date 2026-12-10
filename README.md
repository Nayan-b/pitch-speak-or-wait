# Speak or wait? Timing experiments on the PITCH benchmark

Small experiments on **when** a proactive agent should post a message into a group chat, using the public PITCH benchmark ([paper](https://arxiv.org/abs/2610.25896), [data](https://github.com/Social-Futures-Lab/pitch), MIT). 384 candidate messages, 35 real conversations, human-labelled ideal turns and acceptable windows.

Idea tested: **speak or wait**, deciding at each turn by comparing "is now a good moment?" with "is a better moment coming?".

## 1. Metrics re-implemented and checked

The PITCH repo ships data only, so the metrics are re-implemented from the paper (`pitch_metrics.py`, `endorsement.py`).

| Check | Paper | Ours |
|---|---|---|
| Random baseline: ideal / window / unanimous | 3.7 / 25.5 / 7.6 | 3.7 / 25.5 / 7.6 |
| Lay-human replay: ideal / drift | 23.7% / -8.69 | 23.7% / -8.69 |
| Human endorsement reference: ideal / window | 40.6 / 76.1 | 40.6 / 76.1 |

## 2. Speak or wait

**Replay (A):** turns are revealed one by one; the first "post" is final; never posting counts as a miss. Thresholds are tuned with 5-fold cross-validation over conversations.

| Policy (setting A unless noted) | Ideal % | Window % | Premature % |
|---|---|---|---|
| Paper: 15 LLMs, replay average | 19.0 | 50.5 | 46.4 |
| Paper: lay humans, replay | 23.7 | 53.7 | 39.7 |
| Embedding similarity (MiniLM), first turn above threshold | 18.0 | 47.9 | 36.5 |
| Embedding, learned now-vs-later model | 17.7 | 51.3 | 29.9 |
| Jev 1.13, untuned: first P(now) >= 0.5 | 14.3 | 37.0 | 62.5 |
| Jev 1.13, tuned threshold on P(now) | 27.9 | 59.9 | 26.4 |
| **Jev 1.13, speak-or-wait: P(now) >= 0.625 and >= 1.5 x P(later)** | **34.9** | **64.1** | **23.1** |
| Jev 1.13, (C) full-transcript pick, untuned | 65.1 | 95.6 | 1.6 |

[Jev 1.13](https://openrouter.ai/typesafe/jev-1.13) is a decision model on OpenRouter. It returns probabilities for typed questions instead of text.

Findings:
- **Jev, untuned, posts too early:** 62.5% of its posts come before any acceptable window, which is the paper's failure mode.
- **Adding P(later) helps:** asking "is a better moment coming?" beats the tuned P(now) threshold by **+7.0 pp ideal [+3.6, +10.7]** and **+4.2 pp window [+0.5, +7.8]** (paired bootstrap, 95%). The gain is stable across 5 fold splits.
- **Live decisions are the bottleneck:** with the full transcript, untuned Jev reaches 95.6% window; deciding live, it reaches 37.0%.
- **Waiting for relevance to peak hurts:** for the embedding policies it costs 9 to 12 pp of ideal-turn accuracy. Timing is not the same as relevance.

Endorsement share (the share of the group satisfied, Figure 3 in the paper), window criterion:

| | Window share |
|---|---|
| Human reference | 76.1 |
| Paper: replay average / pick average | 34.5 / 76.8 |
| Jev speak-or-wait (A, tuned) | 49.9 |
| Jev full-transcript pick (C, untuned) | 80.4 |

Caveats:
- Tuned rows use PITCH labels from held-out conversations; the paper's models were not tuned, so those rows are not a head-to-head comparison.
- My 5-turn lookahead (B) run failed (81% premature). This is likely my prompt format ("wait" as one option among five turns), not lookahead itself.
- Jev was run with one prompt wording.
- Small data: 95% intervals are about ±4 to 5 pp.

## Run

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && curl -L -o data/pitch-benchmark-data.json https://raw.githubusercontent.com/Social-Futures-Lab/pitch/master/data/pitch-benchmark-data.json
curl -L -o data/human-baseline-data.csv https://raw.githubusercontent.com/Social-Futures-Lab/pitch/master/data/human-baseline-data.csv
.venv/bin/python reproduce_baselines.py   # section 1
.venv/bin/python speak_or_wait.py         # embedding policies
.venv/bin/python jev_analyze.py           # Jev policies from cached scores (no API needed)
.venv/bin/python jev_abc.py               # Jev settings A/B/C
.venv/bin/python endorsement.py           # endorsement share
```

The Jev scores are cached in `results/jev_*.jsonl`. Re-collecting them needs `OPENROUTER_API_KEY` in `.env`: `jev_replay.py` ($1.56) and `jev_bc.py` ($0.20). Full tables are in `results/`.

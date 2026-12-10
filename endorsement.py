"""Endorsement Share (PITCH paper, Section 3 metric table; Figure 3; Table 6).

Model share for one message = endorsers(x) / N, where N = every annotator of that
message (do-not-surface annotators included, counted as not endorsing a turn).
  ideal  : annotator's best turn == predicted turn
  window : predicted turn inside the annotator's [window_start, window_end]
"mean" = average share over messages; "all" = share of messages endorsed by everyone.
A policy that never posts gets 0 (strict; the paper does not say).

Human reference (leave-one-out): for each placing annotator, the share of the OTHER
annotators who endorse that annotator's best turn. This reproduces the paper exactly
(40.6 / 28.6 / 76.1 / 63.2), which validates the definition.

Writes results/endorsement.md.
"""
from __future__ import annotations

import json
import os

import numpy as np

from pitch_metrics import HERE, DATA

RAW = {x["knowledge_item_id"]: x["individual_annotations"] for x in json.load(open(DATA))}


def endorse(item_id, t):
    A = RAW[item_id]
    if t is None:
        return 0.0, False, 0.0, False
    ei = [(not a["do_not_surface"]) and a["best_turn"] == t for a in A]
    ew = [(not a["do_not_surface"]) and a["window_start"] <= t <= a["window_end"] for a in A]
    return float(np.mean(ei)), all(ei), float(np.mean(ew)), all(ew)


def score(preds):
    r = np.array([endorse(i, preds.get(i)) for i in RAW], dtype=float)
    return 100 * r.mean(axis=0)          # ideal mean, ideal all, window mean, window all


def human_reference():
    rows = []
    for A in RAW.values():
        for a in A:
            if a["do_not_surface"]:
                continue
            O = [o for o in A if o["annotator_id"] != a["annotator_id"]]
            if not O:
                continue
            t = a["best_turn"]
            ei = [(not o["do_not_surface"]) and o["best_turn"] == t for o in O]
            ew = [(not o["do_not_surface"]) and o["window_start"] <= t <= o["window_end"] for o in O]
            rows.append((np.mean(ei), all(ei), np.mean(ew), all(ew)))
    return 100 * np.array(rows, dtype=float).mean(axis=0), len(rows)


def random_expected():
    data = {x["knowledge_item_id"]: x["n_turns"] for x in json.load(open(DATA))}
    out = []
    for i, n in data.items():
        out.append(np.mean([endorse(i, t) for t in range(1, n + 1)], axis=0))
    return 100 * np.array(out, dtype=float).mean(axis=0)


def main():
    import speak_or_wait as sw
    import jev_analyze as ja
    preds = {}
    emb, _ = sw.run_cv(0, sw.objective_window)
    for k in ("naive (first turn above threshold)", "warmup (naive, not before turn m)",
              "learned speak-or-wait (hazard)"):
        preds[f"Embedding {k}"] = emb[k]
    preds["Embedding hindsight argmax (NOT causal)"] = sw.hindsight()
    preds["Jev default (P(now) >= 0.5)"] = {i: sw.p_naive(ja.NOW[i], 0.5) for i in ja.ids_all}
    jcv, _ = ja.cv(0)
    preds.update(jcv)
    preds["Jev hindsight (highest P(now), NOT causal)"] = {i: int(np.argmax(ja.NOW[i])) + 1 for i in ja.ids_all}

    href, n = human_reference()
    L = ["# Endorsement Share (paper's participant-level metric)", "",
         "Share of the message's annotators (do-not-surface annotators included as non-endorsers) whose "
         "ideal turn / acceptable window contains the predicted turn. 'mean' = average over the 384 messages; "
         "'all' = % of messages where every annotator endorses. Never posting = 0.", "",
         "| Row | Ideal mean | Ideal all | Window mean | Window all |", "|---|---|---|---|---|",
         f"| Human reference, ours (leave-one-out, {n} placements) | {href[0]:.1f} | {href[1]:.1f} | {href[2]:.1f} | {href[3]:.1f} |",
         "| Human reference, paper Table 6 (after deliberation) | 40.6 | 28.6 | 76.1 | 63.2 |",
         "| Paper (A) replay, model average* | 11.8 | 5.4 | 34.5 | 18.7 |",
         "| Paper (B) five-turn lookahead, model average* | 14.1 | 6.7 | 36.2 | 21.4 |",
         "| Paper (C) full-transcript pick, model average* | 37.1 | 18.1 | 76.8 | 56.5 |"]
    rnd = random_expected()
    L.append(f"| Random turn (exact expectation, ours) | {rnd[0]:.1f} | {rnd[1]:.1f} | {rnd[2]:.1f} | {rnd[3]:.1f} |")
    for name, p in preds.items():
        s = score(p)
        L.append(f"| {name} | {s[0]:.1f} | {s[1]:.1f} | {s[2]:.1f} | {s[3]:.1f} |")
    L += ["", "*Paper rows: Table 6 as printed labels (A) 37.1/18.1/76.8/56.5 and (C) 11.8/5.4/34.5/18.7. "
          "Figure 3 bars, the Figure 3 caption ('pick reaches the human line') and Section 6 "
          "('Under replay, model placements receive 34.5% endorsement versus 76.1%') all indicate the "
          "(A) and (C) labels are swapped in the printed table, so they are shown swapped here. "
          "This is my reading; worth confirming with the authors."]
    out = os.path.join(HERE, "results", "endorsement.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

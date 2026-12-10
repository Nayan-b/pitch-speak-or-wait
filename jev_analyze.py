"""Evaluate speak-or-wait policies built on Jev 1.13 scores (results/jev_scores.jsonl).

Same protocol as speak_or_wait.py: replay (causal), first post is final, silent = miss,
thresholds tuned on training conversations only (5-fold CV grouped by conversation,
fold seed 0, objective Anyone's Window), results pooled over held-out folds.

Writes results/jev_results.md.
"""
from __future__ import annotations

import itertools
import json
import os
import random

import numpy as np

import speak_or_wait as sw
from pitch_metrics import HERE, score_one, aggregate, bootstrap_ci

CACHE = os.path.join(HERE, "results", "jev_scores.jsonl")
raw = {}
for line in open(CACHE):
    r = json.loads(line)
    raw[r["item_id"]] = r

ids_all = [it.item_id for it in sw.items if it.item_id in raw]
n_none = sum(x is None for r in raw.values() for x in r["now"] + r["later"])
NOW = {i: np.array([0.0 if x is None else x for x in raw[i]["now"]]) for i in ids_all}
LATER = {i: np.array([0.5 if x is None else x for x in raw[i]["later"]]) for i in ids_all}
BOTH = {i: (NOW[i], LATER[i]) for i in ids_all}
cost = sum(r["cost"] for r in raw.values())
tokens = sum(r["tokens"] for r in raw.values())
calls = sum(len(r["now"]) for r in raw.values())

TAUS = [round(float(x), 3) for x in np.arange(0.3, 0.96, 0.025)]
GAMMAS = [0.0, 0.5, 1.0, 1.25, 1.5, 2.0]
POLICIES = {
    "Jev tuned threshold (first P(now) >= tau)": (sw.p_naive, [(t,) for t in TAUS], NOW),
    "Jev tuned threshold + warmup": (sw.p_warmup, list(itertools.product(TAUS, [3, 5, 8, 10, 15])), NOW),
    "Jev speak-or-wait (P(now) >= tau and >= gamma x P(later))": (sw.p_hazard, list(itertools.product(TAUS, GAMMAS)), BOTH),
}


def cv(seed=0):
    out = {n: {} for n in POLICIES}
    chosen = {n: [] for n in POLICIES}
    for test_convs in sw.folds(seed):
        tr = [i for i in ids_all if sw.ITEM[i].conv_id not in test_convs]
        te = [i for i in ids_all if sw.ITEM[i].conv_id in test_convs]
        for name, (fn, grid, sig) in POLICIES.items():
            p = sw.tune(fn, grid, tr, sw.objective_window, sig)
            chosen[name].append(p)
            out[name].update({i: fn(sig[i], *p) for i in te})
    return out, chosen


def paired(pa, pb, key, n=2000, seed=1):
    ra = {i: score_one(sw.ITEM[i], pa[i]) for i in ids_all}
    rb = {i: score_one(sw.ITEM[i], pb[i]) for i in ids_all}
    rng = random.Random(seed)
    d = []
    for _ in range(n):
        s = [ids_all[rng.randrange(len(ids_all))] for _ in ids_all]
        d.append(aggregate([ra[i] for i in s])[key] - aggregate([rb[i] for i in s])[key])
    d.sort()
    return 100 * d[int(0.025 * n)], 100 * d[int(0.975 * n) - 1]


def main():
    items = [sw.ITEM[i] for i in ids_all]
    preds = {"Jev default (first P(now) >= 0.5, no tuning)": {i: sw.p_naive(NOW[i], 0.5) for i in ids_all}}
    cvp, chosen = cv(0)
    preds.update(cvp)
    preds["Jev hindsight (turn with highest P(now), NOT causal)"] = {i: int(np.argmax(NOW[i])) + 1 for i in ids_all}
    emb, _ = sw.run_cv(0, sw.objective_window)
    preds["Embedding naive (from REPORT.md)"] = emb["naive (first turn above threshold)"]
    preds["Embedding learned speak-or-wait (from REPORT.md)"] = emb["learned speak-or-wait (hazard)"]

    L = ["# Jev 1.13 on PITCH replay", "",
         f"Model: typesafe/jev-1.13 via the OpenRouter Decisions API. Items: {len(ids_all)} of 384. "
         f"API calls: {calls:,} (one per turn per message). Input tokens: {tokens:,}. Cost: ${cost:.2f}. "
         f"Missing answers (refusal or wrong type): {n_none}.", "",
         "At every turn Jev saw the group task, the chat so far (last 40 turns at most) and the candidate "
         "message, and answered two yes/no questions with probabilities: P(now) = is now a good moment to "
         "post, and P(later) = is a clearly better moment likely to come later. Policies post at the first "
         "turn their rule says yes; never posting = miss. Thresholds tuned by 5-fold CV grouped by "
         "conversation (seed 0). Brackets: 95% bootstrap intervals.", "",
         "| Policy | Ideal % [CI] | Anyone's window % [CI] | Unanimous % | Premature % | Late % | Drift | Silent % | Position % |",
         "|---|---|---|---|---|---|---|---|---|",
         "| Paper: LLM replay (15 models) | 19.0 | 50.5 | 24.2 | 46.4 | 1.0 | -11.1 | n/r | 26.9 |",
         "| Paper: lay humans replay | 23.7 | 53.7 | 33.2 | 39.7 | n/r | -8.69 | n/r | n/r |"]
    f = lambda v: "" if v is None else f"{100 * v:.1f}"
    for name, p in preds.items():
        m = aggregate([score_one(it, p.get(it.item_id)) for it in items])
        ci_i = bootstrap_ci(items, p, "ideal")
        ci_w = bootstrap_ci(items, p, "window")
        L.append(f"| {name} | {f(m['ideal'])} [{f(ci_i[0])}, {f(ci_i[1])}] | {f(m['window'])} [{f(ci_w[0])}, {f(ci_w[1])}] | "
                 f"{f(m['unan'])} | {f(m['premature'])} | {f(m['late'])} | {m['drift']:+.2f} | {f(m['silent'])} | {f(m['pos'])} |")
    L += ["", "## Chosen settings per fold", ""] + [f"- {n}: {c}" for n, c in chosen.items()]
    L += ["", "## Paired bootstrap differences (percentage points, 95% CI)", "",
          "| Comparison | Window | Ideal | Premature |", "|---|---|---|---|"]
    sow = "Jev speak-or-wait (P(now) >= tau and >= gamma x P(later))"
    thr = "Jev tuned threshold (first P(now) >= tau)"
    for a, b in [(sow, thr), (thr, "Embedding naive (from REPORT.md)"),
                 (sow, "Embedding learned speak-or-wait (from REPORT.md)"),
                 (thr, "Jev default (first P(now) >= 0.5, no tuning)")]:
        cells = [paired(preds[a], preds[b], k) for k in ("window", "ideal", "premature")]
        L.append(f"| {a} minus {b} | " + " | ".join(f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]" for x, (lo, hi) in
                 zip([100 * (aggregate([score_one(sw.ITEM[i], preds[a][i]) for i in ids_all])[k] -
                              aggregate([score_one(sw.ITEM[i], preds[b][i]) for i in ids_all])[k])
                      for k in ("window", "ideal", "premature")], cells)) + " |")
    # simple signal check: mean P(now) inside vs outside windows
    ins, outs, lat_before, lat_in = [], [], [], []
    for i in ids_all:
        it = sw.ITEM[i]
        w0 = min(s for s, _ in it.windows) if it.windows else None
        for t, (pn, pl) in enumerate(zip(NOW[i], LATER[i]), 1):
            (ins if t in it.any_window else outs).append(pn)
            if w0 is not None:
                (lat_before if t < w0 else lat_in).append(pl)
    L += ["", "## Is the signal informative?", "",
          f"- Mean P(now) at turns inside anyone's window: {np.mean(ins):.3f}; outside: {np.mean(outs):.3f}.",
          f"- Mean P(later) before the earliest window opens: {np.mean(lat_before):.3f}; from then on: {np.mean(lat_in):.3f}."]
    out = os.path.join(HERE, "results", "jev_results.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

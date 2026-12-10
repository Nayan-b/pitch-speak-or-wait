"""Task B: "speak or wait" timing policies on PITCH replay, using only a local
embedding-relevance signal (relevance.py). No LLM, no API.

Replay protocol (as in the paper): turns are revealed one at a time; after turn t the
policy says fire / wait using only turns 1..t; the first fire is final. A policy that
never fires is "silent" (scored as a miss, see pitch_metrics.py).

Hyperparameters of every policy are tuned on training conversations only, with
5-fold cross-validation grouped by conversation (no conversation is in both train and
test). Objective: Anyone's Window accuracy. Results are pooled over the 5 test folds.
We repeat with 5 different fold splits and report the mean and range.

Writes results/idea1_results.md and results/idea1_latency.md.
"""
from __future__ import annotations

import itertools
import os
import random
import statistics as st
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

from pitch_metrics import HERE, load_items, evaluate, score_one, aggregate, bootstrap_ci, random_policy_expected
from relevance import compute

warnings.filterwarnings("ignore")
items = load_items()
REL = compute(items)
ITEM = {it.item_id: it for it in items}

# ---------------------------------------------------------------- policies
THETAS = [round(float(x), 3) for x in np.arange(0.0, 0.75, 0.025)]


def first_cross(r, th, start=0):
    for i in range(start, len(r)):
        if r[i] >= th:
            return i
    return None


def ema(r, a):
    s, out = r[0], []
    for x in r:
        s = a * x + (1 - a) * s
        out.append(s)
    return np.array(out)


def p_naive(r, th):                       # fire on first turn above threshold
    i = first_cross(r, th)
    return None if i is None else i + 1


def p_warmup(r, th, m):                   # naive, but never before turn m
    i = first_cross(r, th, start=max(0, m - 1))
    return None if i is None else i + 1


def p_trend(r, th, a, d):                 # fire when high AND no longer rising
    s = ema(r, a)
    for i in range(1, len(s)):
        if s[i] >= th and s[i] - s[i - 1] <= d:
            return i + 1
    return None


def p_peak(r, th, margin, budget):        # after crossing, wait for the peak to pass or budget to run out
    i0 = first_cross(r, th)
    if i0 is None:
        return None
    best = r[i0]
    for i in range(i0, len(r)):
        best = max(best, r[i])
        if r[i] <= best - margin or i - i0 >= budget:
            return i + 1
    return len(r)                         # conversation ends: post at the last turn


def p_delay(r, th, budget):               # pure wait budget: fire `budget` turns after crossing
    i0 = first_cross(r, th)
    return None if i0 is None else min(i0 + budget, len(r) - 1) + 1


def p_fixed(r, T):                        # content-blind control: always fire at turn T
    return min(T, len(r))


GRIDS = {
    "naive (first turn above threshold)": (p_naive, [(t,) for t in THETAS]),
    "warmup (naive, not before turn m)": (p_warmup, list(itertools.product(THETAS, [3, 5, 8, 10, 15, 20, 25]))),
    "trend (high and no longer rising)": (p_trend, list(itertools.product(THETAS, [0.3, 0.5, 1.0], [-0.02, 0.0, 0.02]))),
    "peak-or-budget (wait for peak, max B turns)": (p_peak, list(itertools.product(THETAS, [0.02, 0.05, 0.1], [1, 2, 4, 6, 8, 12]))),
    "fixed delay (fire B turns after crossing)": (p_delay, list(itertools.product(THETAS, [1, 2, 4, 6, 8, 12]))),
    "content-blind fixed turn T": (p_fixed, [(T,) for T in range(1, 61)]),
}

# ---------------------------------------------------------------- learned hazard
def features(r):
    n = len(r)
    s = ema(r, 0.5)
    runmax = np.maximum.accumulate(r)
    prev_max = np.concatenate([[r[0]], runmax[:-1]])
    t = np.arange(1, n + 1)
    last5 = np.array([r[max(0, i - 4): i + 1].mean() for i in range(n)])
    since_max = np.array([i - int(np.argmax(r[: i + 1])) for i in range(n)])
    ds = np.concatenate([[0.0], np.diff(s)])
    return np.column_stack([r, s, runmax, r - prev_max, ds, last5, np.log(t), t / 30.0, since_max / 10.0])


FEAT = {k: features(v) for k, v in REL.items()}


def labels(it, n):
    t = np.arange(1, n + 1)
    now = np.array([x in it.any_window for x in t], dtype=int)
    later = (t < min(s for s, _ in it.windows)).astype(int)   # the window has not opened yet
    return now, later


def fit_hazard(train_ids):
    X = np.vstack([FEAT[i] for i in train_ids])
    yn, yl = zip(*[labels(ITEM[i], len(REL[i])) for i in train_ids])
    m_now = LogisticRegression(max_iter=2000, C=1.0).fit(X, np.concatenate(yn))
    m_later = LogisticRegression(max_iter=2000, C=1.0).fit(X, np.concatenate(yl))
    return m_now, m_later


def hazard_probs(models, ids):
    m_now, m_later = models
    return {i: (m_now.predict_proba(FEAT[i])[:, 1], m_later.predict_proba(FEAT[i])[:, 1]) for i in ids}


def p_hazard(probs, tau, gamma):
    pn, pl = probs                         # speak if P(good now) >= tau AND >= gamma * P(better moment still ahead)
    for i in range(len(pn)):
        if pn[i] >= tau and pn[i] >= gamma * pl[i]:
            return i + 1
    return None


HAZ_GRID = list(itertools.product([round(float(x), 2) for x in np.arange(0.2, 0.86, 0.05)], [0.0, 0.5, 1.0, 1.5]))

# ---------------------------------------------------------------- tuning / CV
def objective_window(ids, preds):
    return sum(int(preds[i] is not None and preds[i] in ITEM[i].any_window) for i in ids) / len(ids)


def make_latency_objective(lam):
    def f(ids, preds):
        return st.mean(utility(ITEM[i], preds[i], lam) for i in ids)
    return f


def utility(it, pred, lam):
    """Spoken-setting toy utility: 1 if inside anyone's window, minus lam per turn of delay
    after the earliest window opening. Silence pays the delay to the end of the conversation."""
    w0 = min(s for s, _ in it.windows)
    if pred is None:
        return -lam * max(0, it.n_turns - w0)
    return int(pred in it.any_window) - lam * max(0, pred - w0)


def tune(fn, grid, ids, objective, sig):
    best, bp = -1e9, None
    for p in grid:
        preds = {i: fn(sig[i], *p) for i in ids}
        v = objective(ids, preds)
        if v > best:
            best, bp = v, p
    return bp


def folds(seed, k=5):
    convs = sorted({it.conv_id for it in items})
    random.Random(seed).shuffle(convs)
    return [set(convs[j::k]) for j in range(k)]


def run_cv(seed, objective):
    out = {name: {} for name in list(GRIDS) + ["learned speak-or-wait (hazard)"]}
    chosen = {name: [] for name in out}
    for test_convs in folds(seed):
        tr = [it.item_id for it in items if it.conv_id not in test_convs]
        te = [it.item_id for it in items if it.conv_id in test_convs]
        for name, (fn, grid) in GRIDS.items():
            p = tune(fn, grid, tr, objective, REL)
            chosen[name].append(p)
            out[name].update({i: fn(REL[i], *p) for i in te})
        models = fit_hazard(tr)
        ptr, pte = hazard_probs(models, tr), hazard_probs(models, te)
        p = tune(p_hazard, HAZ_GRID, tr, objective, ptr)
        chosen["learned speak-or-wait (hazard)"].append(p)
        out["learned speak-or-wait (hazard)"].update({i: p_hazard(pte[i], *p) for i in te})
    return out, chosen


def hindsight():
    """Not causal: sees the whole conversation (analogue of the paper's Pick setting)."""
    return {it.item_id: int(np.argmax(REL[it.item_id])) + 1 for it in items}


# ---------------------------------------------------------------- main
def pct(x):
    return f"{100*x:.1f}"


def paired_boot(preds_a, preds_b, key, n=2000, seed=1):
    ids = [it.item_id for it in items]
    ra = {i: score_one(ITEM[i], preds_a[i]) for i in ids}
    rb = {i: score_one(ITEM[i], preds_b[i]) for i in ids}
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        diffs.append(aggregate([ra[i] for i in s])[key] - aggregate([rb[i] for i in s])[key])
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]


def main():
    lines = ["# Idea 1: speak-or-wait policies on PITCH replay (embedding relevance only)\n",
             "Relevance: all-MiniLM-L6-v2 cosine between the candidate message and the last 3 turns. "
             "All policies are causal except the hindsight row. Hyperparameters tuned on training "
             "conversations only (5-fold CV grouped by conversation, objective = Anyone's Window). "
             "Main table: fold split seed 0. Accuracy denominators are all 384 items (silent = miss); "
             "premature, late, drift and position are over items where the policy fired.\n"]
    res0, chosen0 = run_cv(0, objective_window)
    rnd = random_policy_expected(items)
    lines.append("| Policy | Ideal turn % [95% CI] | Anyone's window % [95% CI] | Unanimous window % | Premature % | Late % | Drift (turns) | Silent % | Position % |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    lines.append(f"| Paper: LLM replay (15 models, Table 3 row A) | 19.0 | 50.5 | 24.2 | 46.4 | 1.0 | -11.1 | n/r | 26.9 |")
    lines.append(f"| Paper: lay humans replay | 23.7 | 53.7 | 33.2 | 39.7 | n/r | -8.69 | n/r | n/r |")
    lines.append(f"| Random turn (exact expectation, ours) | {pct(rnd['ideal'])} | {pct(rnd['window'])} | {pct(rnd['unan'])} | | | | 0 | |")
    allres = dict(res0)
    allres["hindsight argmax relevance (NOT causal, Pick analogue)"] = hindsight()
    for name, preds in allres.items():
        m = evaluate(items, preds)
        ci_i = bootstrap_ci(items, preds, "ideal", n_boot=1000)
        ci_w = bootstrap_ci(items, preds, "window", n_boot=1000)
        lines.append(f"| {name} | {pct(m['ideal'])} [{pct(ci_i[0])}, {pct(ci_i[1])}] | {pct(m['window'])} "
                     f"[{pct(ci_w[0])}, {pct(ci_w[1])}] | {pct(m['unan'])} | {pct(m['premature'])} | {pct(m['late'])} | "
                     f"{m['drift']:+.2f} | {pct(m['silent'])} | {pct(m['pos'])} |")
    lines.append("\nn/r = not reported in the paper. The paper rows use the paper's own scoring; ours use pitch_metrics.py.\n")

    lines.append("## Chosen hyperparameters per fold (seed 0)\n")
    for k, v in chosen0.items():
        lines.append(f"- {k}: {v}")

    lines.append("\n## Paired bootstrap: each policy minus naive (seed 0, 2000 resamples of items)\n")
    lines.append("| Policy | Delta window (pp) 95% CI | Delta ideal (pp) 95% CI | Delta premature (pp) 95% CI |")
    lines.append("|---|---|---|---|")
    base = res0["naive (first turn above threshold)"]
    for name, preds in res0.items():
        if name.startswith("naive"):
            continue
        cells = []
        for key in ["window", "ideal", "premature"]:
            m_a, m_b = evaluate(items, preds)[key], evaluate(items, base)[key]
            lo, hi = paired_boot(preds, base, key)
            cells.append(f"{100*(m_a-m_b):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines.append("\n## Robustness: 5 different fold splits (mean, min to max)\n")
    lines.append("| Policy | Ideal % | Window % | Premature % | Drift |")
    lines.append("|---|---|---|---|---|")
    per = {}
    for seed in range(5):
        r, _ = (res0, None) if seed == 0 else run_cv(seed, objective_window)
        for name, preds in r.items():
            per.setdefault(name, []).append(evaluate(items, preds))
    for name, ms in per.items():
        def c(key, scale=100, f="{:.1f}"):
            v = [m[key] * scale for m in ms]
            return f"{f.format(st.mean(v))} ({f.format(min(v))} to {f.format(max(v))})"
        lines.append(f"| {name} | {c('ideal')} | {c('window')} | {c('premature')} | {c('drift', 1, '{:+.2f}')} |")

    # naive threshold sensitivity (no tuning): shows the relevance-driven early-firing trade-off
    lines.append("\n## Naive policy at fixed thresholds (no tuning, all 384 items)\n")
    lines.append("| Threshold | Ideal % | Window % | Premature % | Silent % | Drift | Position % |")
    lines.append("|---|---|---|---|---|---|---|")
    for th in [0.2, 0.3, 0.4, 0.5, 0.6]:
        m = evaluate(items, {i: p_naive(REL[i], th) for i in REL})
        lines.append(f"| {th} | {pct(m['ideal'])} | {pct(m['window'])} | {pct(m['premature'])} | {pct(m['silent'])} | {m['drift']:+.2f} | {pct(m['pos'])} |")

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", "idea1_results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ------------------------------------------------ latency simulation
    L = ["# Idea 1, spoken extension: simulated per-turn waiting penalty\n",
         "Toy utility per item: U = 1[fired inside anyone's window] - lambda * (turns between the earliest "
         "window opening and the firing turn, floored at 0). A silent policy pays lambda for every turn to the "
         "end of the conversation. Each policy is retuned for each lambda on training folds (seed 0) to "
         "maximise mean U, then scored on held-out folds. This is a simulation on text data, not speech.\n",
         "| lambda | Policy | Mean U | Window % | Premature % | Mean delay after window opens (turns) | Silent % |",
         "|---|---|---|---|---|---|---|"]
    for lam in [0.0, 0.01, 0.02, 0.05, 0.1]:
        r, _ = run_cv(0, make_latency_objective(lam))
        for name in ["naive (first turn above threshold)", "warmup (naive, not before turn m)",
                     "peak-or-budget (wait for peak, max B turns)", "learned speak-or-wait (hazard)",
                     "content-blind fixed turn T"]:
            preds = r[name]
            m = evaluate(items, preds)
            U = st.mean(utility(ITEM[i], preds[i], lam) for i in preds)
            delays = [max(0, preds[i] - min(s for s, _ in ITEM[i].windows)) for i in preds if preds[i] is not None]
            L.append(f"| {lam} | {name} | {U:.3f} | {pct(m['window'])} | {pct(m['premature'])} | "
                     f"{st.mean(delays):.2f} | {pct(m['silent'])} |")
    open(os.path.join(HERE, "results", "idea1_latency.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

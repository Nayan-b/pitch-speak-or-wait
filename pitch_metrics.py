"""PITCH metrics, reimplemented from the paper's definitions (arXiv 2610.25896v2, Sec. 3).

Definitions used here (our reading of the paper):
  Anyone's Ideal Turn : predicted turn is some annotator's ideal turn
                        (ground_truth.accepted_best_turns).
  Anyone's Window     : predicted turn falls inside some annotator's acceptable
                        window (union of the windows, as a set of turns).
  Unanimous Window    : predicted turn falls inside every annotator's window.
                        Defined only where the windows intersect AND no annotator
                        chose do-not-surface. This gives 296 of 384 items, which
                        matches the paper's "defined on 296 of 384 messages".
  Timing Drift        : signed turns from the nearest ideal turn (+ late, - early).
  Premature           : predicted turn is before every annotator's window opens.
  Late                : predicted turn is after every annotator's window closes.
  Position            : predicted turn / number of turns in the conversation.

A prediction of None means the policy never fired ("silent"). The paper does not
say how silence is scored. We count it as a miss for the three accuracy metrics
(denominator = all items) and exclude it from drift, premature, late, position.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "pitch-benchmark-data.json")


@dataclass
class Item:
    item_id: str
    conv_id: str
    scenario: str
    n_turns: int
    turns: list          # list of dicts: turn_number, speaker, text
    message: str         # neutralized_ideal_response
    best: set            # accepted ideal turns
    windows: list        # list of (start, end)
    any_window: set
    unanimous: set | None  # None when the metric is not defined for this item


def load_items(path: str = DATA, window_def: str = "set", unanimous_def: str = "no_dns") -> list[Item]:
    """window_def: "set" = union of the annotators' windows as a set of turns (default);
                   "span" = every turn from the earliest window start to the latest window end.
    unanimous_def: "no_dns" = defined only if windows intersect and nobody chose
                   do-not-surface (default, gives 296 items as in Table 3);
                   "nonempty" = defined whenever the placed windows intersect (329 items).
    The defaults reproduce the paper's Table 3 random baseline exactly; the variants
    ("span", "nonempty") reproduce the paper's lay-human baseline numbers exactly.
    """
    with open(path) as f:
        raw = json.load(f)
    items = []
    for x in raw:
        g = x["ground_truth"]
        wins = [tuple(w) for w in g["acceptable_windows"]]
        if window_def == "set":
            any_w = {t for s, e in wins for t in range(s, e + 1)}
        else:
            any_w = set(range(min(s for s, _ in wins), max(e for _, e in wins) + 1))
        lo, hi = max(s for s, _ in wins), min(e for _, e in wins)
        ok = lo <= hi and (unanimous_def == "nonempty" or g["n_dns"] == 0)
        unan = set(range(lo, hi + 1)) if ok else None
        items.append(Item(
            item_id=x["knowledge_item_id"], conv_id=x["conversation_id"],
            scenario=x["scenario"], n_turns=x["n_turns"], turns=x["turns"],
            message=x["neutralized_ideal_response"], best=set(g["accepted_best_turns"]),
            windows=wins, any_window=any_w, unanimous=unan))
    return items


def drift(pred: int, best: set) -> int:
    # nearest ideal turn; on a tie take the earlier ideal turn
    nearest = min(best, key=lambda b: (abs(pred - b), b))
    return pred - nearest


def score_one(item: Item, pred: int | None) -> dict:
    if pred is None:
        return dict(ideal=0, window=0, unan=(0 if item.unanimous is not None else None),
                    silent=1, drift=None, premature=None, late=None, pos=None)
    return dict(
        ideal=int(pred in item.best),
        window=int(pred in item.any_window),
        unan=(int(pred in item.unanimous) if item.unanimous is not None else None),
        silent=0,
        drift=drift(pred, item.best),
        premature=int(pred < min(s for s, _ in item.windows)),
        late=int(pred > max(e for _, e in item.windows)),
        pos=pred / item.n_turns,
    )


def _mean(v):
    v = [a for a in v if a is not None]
    return sum(v) / len(v) if v else float("nan")


def aggregate(rows: list[dict]) -> dict:
    fired = [r for r in rows if not r["silent"]]
    return dict(
        n=len(rows),
        ideal=_mean([r["ideal"] for r in rows]),
        window=_mean([r["window"] for r in rows]),
        unan=_mean([r["unan"] for r in rows]),
        n_unan=sum(r["unan"] is not None for r in rows),
        silent=_mean([r["silent"] for r in rows]),
        premature=_mean([r["premature"] for r in fired]),
        late=_mean([r["late"] for r in fired]),
        drift=_mean([r["drift"] for r in fired]),
        drift_if_early=_mean([r["drift"] for r in fired if r["drift"] < 0]),
        pos=_mean([r["pos"] for r in fired]),
    )


def evaluate(items: list[Item], preds: dict) -> dict:
    return aggregate([score_one(it, preds.get(it.item_id)) for it in items])


def bootstrap_ci(items, preds, key="ideal", n_boot=2000, seed=0):
    """95% percentile bootstrap, resampling items (as in the paper's Table 3 note)."""
    rows = [score_one(it, preds.get(it.item_id)) for it in items]
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        s = [rows[rng.randrange(len(rows))] for _ in rows]
        vals.append(aggregate(s)[key])
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


def random_policy_expected(items: list[Item]) -> dict:
    """Exact expectation of a uniform random turn over 1..n_turns."""
    ideal = _mean([len(it.best) / it.n_turns for it in items])
    window = _mean([len(it.any_window) / it.n_turns for it in items])
    unan = _mean([len(it.unanimous) / it.n_turns for it in items if it.unanimous is not None])
    return dict(ideal=ideal, window=window, unan=unan)


def random_policy_sample(items: list[Item], seed: int) -> dict:
    rng = random.Random(seed)
    return {it.item_id: rng.randint(1, it.n_turns) for it in items}


def fmt(m: dict) -> str:
    return (f"ideal {100*m['ideal']:.1f}% | window {100*m['window']:.1f}% | "
            f"unanimous {100*m['unan']:.1f}% (n={m['n_unan']}) | premature {100*m['premature']:.1f}% | "
            f"late {100*m['late']:.1f}% | drift {m['drift']:+.2f} | silent {100*m['silent']:.1f}% | "
            f"pos {100*m['pos']:.1f}%")

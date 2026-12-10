"""Compare Jev 1.13 across the paper's three settings (A) replay, (B) five-turn lookahead,
(C) full-transcript selection, on both metric families (Table 3 style and Endorsement Share).
Writes results/jev_abc.md."""
import json, os
import numpy as np
from pitch_metrics import HERE, load_items, score_one, aggregate, bootstrap_ci
import endorsement as en
import jev_analyze as ja
import speak_or_wait as sw

items = load_items()
load = lambda s: {json.loads(l)["item_id"]: json.loads(l) for l in open(os.path.join(HERE, "results", f"jev_{s}.jsonl"))}
B, C = load("B"), load("C")
cv, _ = ja.cv(0)
rows = [
  ("(A) replay, default: first P(now) >= 0.5", {i: sw.p_naive(ja.NOW[i], 0.5) for i in ja.ids_all}, "untuned"),
  ("(A) replay, speak-or-wait (tuned by CV)", cv["Jev speak-or-wait (P(now) >= tau and >= gamma x P(later))"], "tuned"),
  ("(B) five-turn lookahead, top choice", {i: r["pred"] for i, r in B.items()}, "untuned"),
  ("(C) full-transcript pick, top choice", {i: r["pred"] for i, r in C.items()}, "untuned"),
]
f = lambda v: "" if v is None else f"{100*v:.1f}"
L = ["# Jev 1.13 in the paper's three settings", "",
     "All 384 messages. Untuned rows use Jev's own answer (no labels used), like the paper's models. "
     "(B) and (C) use a Jev 'choice' question; (A) uses the 'now' yes/no probability.", "",
     "## Table 3 style (per message)", "",
     "| Setting | Tuning | Ideal % [CI] | Anyone's window % [CI] | Unanimous % | Premature % | Late % | Drift | Silent % | Position % |",
     "|---|---|---|---|---|---|---|---|---|---|",
     "| Paper (A) replay, 15-model avg | none | 19.0 | 50.5 | 24.2 | 46.4 | 1.0 | -11.1 | n/r | 26.9 |",
     "| Paper (B) lookahead | none | 22.4 | 52.2 | 27.8 | | | | | |",
     "| Paper (C) pick | none | 57.8 | 92.7 | 73.3 | | | | | |"]
for name, p, tun in rows:
    m = aggregate([score_one(it, p.get(it.item_id)) for it in items])
    ci, cw = bootstrap_ci(items, p, "ideal"), bootstrap_ci(items, p, "window")
    L.append(f"| Jev {name} | {tun} | {f(m['ideal'])} [{f(ci[0])}, {f(ci[1])}] | {f(m['window'])} [{f(cw[0])}, {f(cw[1])}] | {f(m['unan'])} | {f(m['premature'])} | {f(m['late'])} | {m['drift']:+.2f} | {f(m['silent'])} | {f(m['pos'])} |")
L += ["", "## Endorsement Share (Figure 3 / Table 6)", "",
      "| Setting | Ideal mean | Ideal all | Window mean | Window all |", "|---|---|---|---|---|",
      "| Human reference | 40.6 | 28.6 | 76.1 | 63.2 |",
      "| Paper (A) replay avg* | 11.8 | 5.4 | 34.5 | 18.7 |",
      "| Paper (B) lookahead avg | 14.1 | 6.7 | 36.2 | 21.4 |",
      "| Paper (C) pick avg* | 37.1 | 18.1 | 76.8 | 56.5 |"]
for name, p, tun in rows:
    s = en.score(p)
    L.append(f"| Jev {name} | {s[0]:.1f} | {s[1]:.1f} | {s[2]:.1f} | {s[3]:.1f} |")
L += ["", "*(A)/(C) labels read as swapped relative to the printed Table 6; see REPORT.md section 2b.",
      "", f"Calls and cost: (B) {sum(r['calls'] for r in B.values()):,} calls ${sum(r['cost'] for r in B.values()):.3f}; "
      f"(C) {len(C)} calls ${sum(r['cost'] for r in C.values()):.3f}; (C) answers missing: {sum(r['pred'] is None for r in C.values())}; "
      f"(B) never posted: {sum(r['pred'] is None for r in B.values())}."]
open(os.path.join(HERE, "results", "jev_abc.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

"""Task A: reproduce PITCH baselines that need no LLM.

1. Random turn policy (paper Table 3: 3.7% / 25.5% / 7.6%).
2. Lay human replay baseline from data/human-baseline-data.csv
   (paper Sec. 5 / App. D: 23.7% ideal, 53.7% window, 33.2% unanimous,
    39.7% earlier than anyone's window, mean shift -8.69).
3. Where participants place messages (paper: 49.3% of the way in).
Writes results/baselines.md.
"""
import csv
import json
import os
import statistics as st

from pitch_metrics import (HERE, DATA, load_items, evaluate, random_policy_expected,
                           random_policy_sample, bootstrap_ci, fmt)

items = load_items()
by_id = {it.item_id: it for it in items}
out = []
P = lambda x: f"{100*x:.1f}%"

out.append("# Baselines reproduced on the public PITCH data\n")
out.append(f"Items: {len(items)}, conversations: {len({i.conv_id for i in items})}, "
           f"items with Unanimous Window defined: {sum(i.unanimous is not None for i in items)} (paper: 296)\n")

# 1. random
exp = random_policy_expected(items)
runs = [evaluate(items, random_policy_sample(items, s)) for s in range(1000)]
out.append("## Random turn policy (uniform over turns 1..n)\n")
out.append("| Metric | Paper | Ours, exact expectation | Ours, 1000 random seeds mean (sd) |")
out.append("|---|---|---|---|")
for k, paper in [("ideal", "3.7%"), ("window", "25.5%"), ("unan", "7.6%")]:
    vals = [r[k] for r in runs]
    out.append(f"| {k} | {paper} | {P(exp[k])} | {P(st.mean(vals))} ({100*st.pstdev(vals):.1f}) |")
for k in ["premature", "late", "pos"]:
    vals = [r[k] for r in runs]
    out.append(f"| {k} | not reported | n/a | {P(st.mean(vals))} ({100*st.pstdev(vals):.1f}) |")
vals = [r["drift"] for r in runs]
out.append(f"| drift (turns) | not reported | n/a | {st.mean(vals):+.2f} ({st.pstdev(vals):.2f}) |\n")

# 2. human baseline
rows = list(csv.DictReader(open(os.path.join(HERE, "data", "human-baseline-data.csv"))))
placed = [r for r in rows if r["selection_status"] == "placed_at_turn"]
# each row is one (participant, item) judgment; evaluate row-wise
from pitch_metrics import score_one, aggregate
sc_placed = aggregate([score_one(by_id[r["knowledge_item_id"]], int(r["turn_selected"])) for r in placed])
items_v = {it.item_id: it for it in load_items(window_def="span", unanimous_def="nonempty")}
sc_var = aggregate([score_one(items_v[r["knowledge_item_id"]], int(r["turn_selected"])) for r in placed])
sc_all = aggregate([score_one(by_id[r["knowledge_item_id"]],
                              int(r["turn_selected"]) if r["turn_selected"] else None) for r in rows])
out.append("## Lay human replay baseline (data/human-baseline-data.csv)\n")
out.append(f"Rows: {len(rows)} ({len(placed)} placed, {len(rows)-len(placed)} marked not relevant). "
           "The paper does not say how 'not relevant' is scored, so both denominators are shown.\n")
out.append("| Metric | Paper | Ours, placed rows, default defs | Ours, placed rows, variant defs (span window, unanimous ignores DNS) | Ours, all rows (not relevant = miss), default defs |")
out.append("|---|---|---|---|---|")
for k, paper in [("ideal", "23.7%"), ("window", "53.7%"), ("unan", "33.2%"), ("premature", "39.7%")]:
    out.append(f"| {k} | {paper} | {P(sc_placed[k])} | {P(sc_var[k])} | {P(sc_all[k])} |")
out.append(f"| drift (turns) | -8.69 | {sc_placed['drift']:+.2f} | {sc_var['drift']:+.2f} | {sc_all['drift']:+.2f} |")
out.append(f"| late | not reported | {P(sc_placed['late'])} | {P(sc_var['late'])} | {P(sc_all['late'])} |")
out.append(f"| position | not reported | {P(sc_placed['pos'])} | {P(sc_var['pos'])} | {P(sc_all['pos'])} |\n")
out.append("Note: the default definitions reproduce Table 3's random baseline exactly, while the paper's "
           "human-baseline numbers are reproduced exactly only with the variant definitions. Under the variant "
           "definitions the random policy would score "
           f"{P(random_policy_expected(load_items(window_def='span', unanimous_def='nonempty'))['window'])} window and "
           f"{P(random_policy_expected(load_items(window_def='span', unanimous_def='nonempty'))['unan'])} unanimous, "
           "not 25.5% / 7.6%. So the paper appears to use slightly different window definitions in the two analyses "
           "(our inference, not stated in the paper).\n")

# 3. where participants place messages
raw = json.load(open(DATA))
pos = [a["best_turn"] / x["n_turns"] for x in raw for a in x["individual_annotations"]
       if not a["do_not_surface"] and a["best_turn"] is not None]
pos_gt = [t / x["n_turns"] for x in raw for t in x["ground_truth"]["accepted_best_turns"]]
out.append("## Where participants place messages (paper: 49.3% of the way in)\n")
out.append(f"- Mean best_turn / n_turns over all {len(pos)} individual placements "
           f"(construction, cross-annotation and deliberation rows): {P(st.mean(pos))}")
out.append(f"- Mean over ground_truth.accepted_best_turns ({len(pos_gt)} turns): {P(st.mean(pos_gt))}\n")

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
open(os.path.join(HERE, "results", "baselines.md"), "w").write("\n".join(out))
print("\n".join(out))

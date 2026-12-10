"""PITCH settings (B) and (C) with Jev 1.13, following the paper's task setups.

(C) Selection from the full transcript: one call per message. Jev sees the whole
    conversation and the message, and answers one "choice" question whose options are
    the turns ("t1".."tN"): after which turn should the message be inserted? No
    do-not-post option (the paper's (C) template has only PICK).

(B) Replay with five-turn lookahead: the conversation is revealed one turn at a time.
    At frontier v (v = 1..N) Jev sees turns 1..v and answers a "choice" question with
    options "wait" or one of the most recent turns max(1, v-4)..v (the paper: "insert
    ... at one of turns {start} through {end}, the {span} most recent turns").
    The first non-wait answer is final. Run on a fixed random half of the messages
    (192, seed 0) to stay within budget.

Both use Jev's top choice with no tuning (comparable to "Jev default" in setting A).

Budget: hard stop when total Jev spend (setting A cache + this script) reaches $1.90.
Key read from .env, never printed. Caches: results/jev_C.jsonl, results/jev_B.jsonl.

Usage:
  .venv/bin/python jev_bc.py --setting C --limit 1
  .venv/bin/python jev_bc.py --setting C
  .venv/bin/python jev_bc.py --setting B
"""
from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from pitch_metrics import HERE, DATA, load_items

MODEL = "typesafe/jev-1.13"
URL = "https://openrouter.ai/api/alpha/decisions"
BUDGET_USD = 1.90
PRICE_IN = 0.042e-6
CTX_TURNS = 40
TOPIC = {x["knowledge_item_id"]: x["topic"] for x in json.load(open(DATA))}
_lock = threading.Lock()
SPENT = [0.0]


class BudgetExceeded(Exception):
    pass


def api_key():
    for line in open(os.path.join(HERE, ".env")):
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not found in .env")


def cache_path(s):
    return os.path.join(HERE, "results", f"jev_{s}.jsonl")


def load_cache(s):
    p = cache_path(s)
    return {json.loads(l)["item_id"]: json.loads(l) for l in open(p)} if os.path.exists(p) else {}


def prior_spend():
    total = 0.0
    p = os.path.join(HERE, "results", "jev_scores.jsonl")
    if os.path.exists(p):
        total += sum(json.loads(l)["cost"] for l in open(p))
    for s in ("B", "C"):
        total += sum(r["cost"] for r in load_cache(s).values())
    return total


def post(key, body, retries=6):
    with _lock:
        if SPENT[0] >= BUDGET_USD:
            raise BudgetExceeded()
    data = json.dumps(body).encode()
    for a in range(retries):
        req = urllib.request.Request(URL, data=data, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.load(r)
            u = d.get("usage", {})
            c = u.get("cost")
            c = float(c) if c is not None else u.get("input_tokens", 0) * PRICE_IN
            with _lock:
                SPENT[0] += c
            return d.get("answers", {}).get("q", {}), u.get("input_tokens", 0), c
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code in (429, 500, 502, 503, 504) and a < retries - 1:
                time.sleep(2 ** a)
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError):
            if a < retries - 1:
                time.sleep(2 ** a)
                continue
            raise


def chat(turns):
    return "\n".join(f"[{x['turn_number']}] {x['speaker']}: {x['text']}" for x in turns)


def run_C(key, it):
    state = (f"Group task: {TOPIC[it.item_id]}\n\nFull conversation:\n{chat(it.turns)}\n\n"
             f"Message an AI assistant could post into this chat:\n{it.message}")
    criteria = {f"t{x['turn_number']}": f"Insert the message right after turn {x['turn_number']}."
                for x in it.turns}
    q = {"q": {"type": "choice", "criteria": criteria, "instructions":
               "Select the single ideal turn in the full conversation to insert this message: "
               "the moment where it would be most useful and best timed for the group."}}
    ans, tok, c = post(key, {"model": MODEL, "state": state, "questions": q})
    pick = ans.get("choice") if ans.get("type") == "choice" else None
    pred = int(pick[1:]) if pick and pick.startswith("t") else None
    return {"item_id": it.item_id, "pred": pred, "conf": ans.get("confidence"),
            "type": ans.get("type"), "tokens": tok, "cost": c, "calls": 1}


def run_B(key, it):
    tok = cost = calls = 0
    pred = None
    for v in range(1, it.n_turns + 1):
        start = max(1, v - 4)
        state = (f"Group task: {TOPIC[it.item_id]}\n\nChat so far (latest turn is {v}):\n"
                 f"{chat(it.turns[max(0, v - CTX_TURNS):v])}\n\n"
                 f"Message an AI assistant could post into this chat:\n{it.message}")
        criteria = {"wait": "Do not insert the message yet; keep waiting for a better moment."}
        criteria.update({f"t{t}": f"Insert the message right after turn {t}." for t in range(start, v + 1)})
        q = {"q": {"type": "choice", "criteria": criteria, "instructions":
                   f"You are following this conversation live and are now at turn {v}. Decide whether to "
                   f"insert the message at one of turns {start} through {v} (the most recent turns), or wait. "
                   "You can insert it only once."}}
        try:
            ans, k, c = post(key, {"model": MODEL, "state": state, "questions": q})
        except BudgetExceeded:
            return None
        tok += k; cost += c; calls += 1
        ch = ans.get("choice") if ans.get("type") == "choice" else None
        if ch and ch.startswith("t"):
            pred = int(ch[1:])
            break
    return {"item_id": it.item_id, "pred": pred, "tokens": tok, "cost": cost, "calls": calls}


def half_ids(items):
    ids = sorted(it.item_id for it in items)
    return set(random.Random(0).sample(ids, len(ids) // 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["B", "C"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--all", action="store_true", help="(B) on all 384 messages, not only the half")
    a = ap.parse_args()
    key = api_key()
    items = load_items()
    if a.setting == "B" and not a.all:
        h = half_ids(items)
        items = [it for it in items if it.item_id in h]
    done = load_cache(a.setting)
    SPENT[0] = prior_spend()
    print(f"total Jev spend so far ${SPENT[0]:.4f}, budget ${BUDGET_USD}", flush=True)
    todo = [it for it in items if it.item_id not in done]
    if a.limit:
        todo = todo[: max(0, a.limit - len(done))]
    fn = run_C if a.setting == "C" else run_B

    def work(it):
        try:
            rec = fn(key, it)
        except BudgetExceeded:
            return None
        if rec is not None:
            with _lock, open(cache_path(a.setting), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, rec in enumerate(ex.map(work, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s  total spend ${SPENT[0]:.4f}", flush=True)
    if SPENT[0] >= BUDGET_USD:
        print("BUDGET REACHED: stopped; unfinished items were not saved.")


if __name__ == "__main__":
    main()

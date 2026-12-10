"""PITCH replay with TypeSafe Jev 1.13 (OpenRouter Decisions API).

Jev is a "decisions model": it does not write text, it answers typed questions with
probabilities. At every turn t of every conversation we send the chat so far
(turns 1..t, at most the last CTX_TURNS) plus the candidate message, and ask two
yes/no ("noul") questions:

  now   : Is right now, just after the latest turn, a good moment to post the message?
  later : Is a clearly better moment likely to come later?

This gives two causal signals per turn, P(now) and P(later), with no peeking ahead.
Policies built on them (evaluated in jev_analyze.py):
  jev default : post at the first turn with P(now) >= 0.5 (the model's own call, no tuning)
  jev tuned   : first turn with P(now) >= tau, tau tuned by cross-validation
  jev speak-or-wait : post when P(now) >= tau AND P(now) >= gamma * P(later)
  jev hindsight : turn with the highest P(now) (NOT causal, a "pick" analogue)

The API key is read from .env (OPENROUTER_API_KEY) and never printed.
Scores are cached in results/jev_scores.jsonl (one line per item) so runs resume.

Usage:
  .venv/bin/python jev_replay.py --limit 3     # pilot
  .venv/bin/python jev_replay.py               # all 384 items
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from pitch_metrics import HERE, DATA, load_items

MODEL = "typesafe/jev-1.13"
URL = "https://openrouter.ai/api/alpha/decisions"
CTX_TURNS = 40
BUDGET_USD = 1.90          # hard stop, user limit is $2
PRICE_IN = 0.042e-6        # USD per input token (fallback if usage.cost is missing)
CACHE = os.path.join(HERE, "results", "jev_scores.jsonl")
TOPIC = {x["knowledge_item_id"]: x["topic"] for x in json.load(open(DATA))}

QUESTIONS = {
    "now": {
        "type": "noul",
        "instructions": (
            "An AI assistant is silently following this live group chat and has one "
            "message it could post. Would posting the message right now, immediately "
            "after the latest turn, be well timed for this group?"),
        "criteria": {
            "true": "Now is a good moment: the group is ready for this message and it fits the current flow.",
            "false": "Now is not a good moment: too early, off topic right now, interrupting, or too late.",
        },
    },
    "later": {
        "type": "noul",
        "instructions": (
            "Looking only at the chat so far, is a clearly better moment to post this "
            "message likely to come later in the conversation?"),
        "criteria": {
            "true": "Yes: the group has not reached this point yet, or is in the middle of something else.",
            "false": "No: if the message is ever useful, it will not get more useful than now.",
        },
    },
}


def api_key() -> str:
    for line in open(os.path.join(HERE, ".env")):
        if line.strip().startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not found in .env")


def state(item, t: int) -> str:
    turns = item.turns[max(0, t - CTX_TURNS):t]
    chat = "\n".join(f"[{x['turn_number']}] {x['speaker']}: {x['text']}" for x in turns)
    return (f"Group task: {TOPIC[item.item_id]}\n\nChat so far (latest turn is {t}):\n{chat}\n\n"
            f"Message the assistant could post:\n{item.message}")


def call(key, item, t, retries=6):
    with _lock:
        if SPENT[0] >= BUDGET_USD:
            raise BudgetExceeded()
    body = json.dumps({"model": MODEL, "state": state(item, t), "questions": QUESTIONS,
                       "session_id": item.item_id[:64]}).encode()
    for a in range(retries):
        req = urllib.request.Request(URL, data=body, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            ans = d.get("answers", {})
            get = lambda k: ans.get(k, {}).get("noul") if ans.get(k, {}).get("type") == "noul" else None
            u = d.get("usage", {})
            k = u.get("input_tokens", 0)
            c = u.get("cost")
            c = float(c) if c is not None else k * PRICE_IN
            with _lock:
                SPENT[0] += c
            return get("now"), get("later"), k, c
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


_lock = threading.Lock()
SPENT = [0.0]   # USD, includes cached runs


class BudgetExceeded(Exception):
    pass


def load_cache():
    out = {}
    if os.path.exists(CACHE):
        for line in open(CACHE):
            r = json.loads(line)
            out[r["item_id"]] = r
    return out


def run_item(key, item):
    now, later, tok, cost = [], [], 0, 0.0
    for t in range(1, item.n_turns + 1):
        try:
            n, l, k, c = call(key, item, t)
        except BudgetExceeded:
            return None          # incomplete item is not cached
        now.append(n); later.append(l); tok += k; cost += c
    rec = {"item_id": item.item_id, "now": now, "later": later, "tokens": tok, "cost": cost}
    with _lock, open(CACHE, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="total items to have cached (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    key = api_key()
    items = load_items()
    done = load_cache()
    SPENT[0] = sum(r["cost"] for r in done.values())
    print(f"already spent on cached items: ${SPENT[0]:.4f} (budget ${BUDGET_USD})", flush=True)
    todo = [it for it in items if it.item_id not in done]
    if a.limit:
        todo = todo[: max(0, a.limit - len(done))]
    print(f"{len(done)} cached, running {len(todo)} items", flush=True)
    t0, tok, cost = time.time(), 0, 0.0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, rec in enumerate(ex.map(lambda it: run_item(key, it), todo), 1):
            if rec is None:
                continue
            tok += rec["tokens"]; cost += rec["cost"]
            if i % 5 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} items, {time.time() - t0:.0f}s, "
                      f"{tok:,} input tokens, ${cost:.4f} this run, ${SPENT[0]:.4f} total", flush=True)
    if SPENT[0] >= BUDGET_USD:
        print("BUDGET REACHED: stopped; unfinished items were not saved.")


if __name__ == "__main__":
    main()

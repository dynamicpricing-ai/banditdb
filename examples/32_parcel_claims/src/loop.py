"""
The decision loop, run for every policy on one shared claim stream.

For each claim: the policy picks an action -> the simulator returns the outcome ->
learning policies get the outcome back. BanditDB enforces its own refund budget; the
baselines are held to the same budget here (once it is spent, refund is not allowed).
"""
from __future__ import annotations

import time

import pandas as pd

from .world import ACTIONS


def run_policy(policy, contexts: pd.DataFrame, claim_ids, sim, n: int, refund_cap: int,
               enforce_budget: bool = True, progress: bool = False) -> pd.DataFrame:
    rows = []
    refunds = 0
    records = contexts.iloc[:n].to_dict("records")
    t0 = time.time()
    for i, x in enumerate(records):
        allowed = [a for a in ACTIONS if a != "refund" or not enforce_budget or refunds < refund_cap]
        if getattr(policy, "name", "") == "LLM-only":
            a = policy.choose(i, x, allowed, claim_id=claim_ids[i])
        else:
            a = policy.choose(i, x, allowed)
        refunds += a == "refund"
        out = sim.step(i, a)
        if hasattr(policy, "learn"):
            policy.learn(i, a, out)
        rows.append((i, a, out.retained, out.cost_usd, out.reward_usd, refunds))
        if progress and (i + 1) % 500 == 0:
            print(f"  {policy.name}: {i + 1:,} claims, {time.time() - t0:.0f}s")
    df = pd.DataFrame(rows, columns=["claim", "action", "retained", "cost_usd", "reward_usd", "refunds_used"])
    df["policy"] = policy.name
    return df

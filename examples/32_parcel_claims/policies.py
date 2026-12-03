"""
policies.py: who decides, and the loop that runs them.

A policy looks at one claim's context and picks an action. Four of them run on the same
4,000 claims:

    BanditDB    learns from every outcome, and keeps refunds inside a budget by itself
    Random      picks any action
    Fixed rule  what a support team writes on day one
    Oracle      the ceiling: it knows the hidden rules of the world

    import policies
    db = policies.connect()
    results = policies.run(data, db)     # {policy name: one row per claim}
    policies.summary(results)

The file, top to bottom:
    1. Settings
    2. BanditDB: connect, create the campaign, predict and reward
    3. The baselines
    4. The loop
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from banditdb import Client, PacingConfig, ResourceConstraint

import world
from world import ACTIONS, FEATURES

# ─────────────────────────────────────────────────────────────────────────────
# 1. Settings
# ─────────────────────────────────────────────────────────────────────────────

N_CLAIMS = 4_000                  # claims per run
REFUND_CAP = 480                  # refunds allowed in a run: 12% of the claims
CAMPAIGN_ID = "parcel_claims"
ALGORITHM = "thompson_sampling"   # randomises each choice, which makes "why it chose that" possible
ALPHA = 0.3                       # how much it explores


# ─────────────────────────────────────────────────────────────────────────────
# 2. BanditDB
# ─────────────────────────────────────────────────────────────────────────────

def connect() -> Client:
    """BanditDB cloud if BANDITDB_URL and BANDITDB_API_KEY are set, else a local server."""
    url = os.environ.get("BANDITDB_URL", "http://localhost:8080")
    db = Client(url, api_key=os.environ.get("BANDITDB_API_KEY"))
    if not db.health():
        raise RuntimeError(
            f"No BanditDB server at {url}. Start one locally with\n"
            "    docker run -d -p 8080:8080 simeonlukov/banditdb:latest\n"
            "or set BANDITDB_URL and BANDITDB_API_KEY for BanditDB cloud (free tier: banditdb.com).")
    return db


def create_campaign(db: Client, campaign_id: str = CAMPAIGN_ID, refund_cap: int = REFUND_CAP,
                    horizon: int = N_CLAIMS) -> None:
    """Four actions, the named context, and a refund budget BanditDB enforces itself.
    Deletes the campaign first if it exists, so every run starts from zero."""
    if any(c.get("campaign_id") == campaign_id for c in db.list_campaigns()):
        db.delete_campaign(campaign_id)
    db.create_campaign(
        campaign_id,
        arms=ACTIONS,
        features=FEATURES,
        algorithm=ALGORITHM,
        alpha=ALPHA,
        pacing=PacingConfig(resources=[
            ResourceConstraint(name="refunds", budget=float(refund_cap), horizon=horizon,
                               arm_costs={"refund": 1.0}),
        ]),
        metadata={"reward": world.reward_formula(), "data": "synthetic", "example": "32_parcel_claims"},
    )


class BanditDB:
    name = "BanditDB"

    def __init__(self, db: Client, campaign_id: str = CAMPAIGN_ID):
        self.db = db
        self.campaign_id = campaign_id
        self.pending = {}                       # claim -> interaction_id, until its outcome is known

    def choose(self, i, x, allowed):
        exclude = [a for a in ACTIONS if a not in allowed] or None
        action, interaction_id = self.db.predict(self.campaign_id, x, exclude_arms=exclude)
        self.pending[i] = interaction_id
        return action

    def learn(self, i, action, outcome):
        self.db.reward(self.pending.pop(i), outcome.reward)


# ─────────────────────────────────────────────────────────────────────────────
# 3. The baselines. Each gets the same context, and the same refund budget: once it is
#    spent, "refund" is no longer in `allowed`.
# ─────────────────────────────────────────────────────────────────────────────

class Random:
    name = "Random"

    def __init__(self, seed=world.SEED):
        self.rng = np.random.default_rng(seed)

    def choose(self, i, x, allowed):
        return allowed[self.rng.integers(len(allowed))]


class FixedRule:
    """Refund if lost, specialist if angry, otherwise replacement."""
    name = "Fixed rule"

    def choose(self, i, x, allowed):
        if x["is_lost"] and "refund" in allowed:
            return "refund"
        if x["sentiment_anger"] > 0.7:
            return "support_specialist"
        return "replacement"


class Oracle:
    """
    The best any policy could do. It knows each customer's hidden kind, so it picks the
    action with the most expected dollars. Refunds get a price, set so that it uses exactly
    the refund budget, on the claims where a refund is worth the most.
    """
    name = "Oracle"

    def __init__(self, sim, n=N_CLAIMS, refund_cap=REFUND_CAP):
        self.ev = np.array([[sim.expected_reward_usd(i, a) for a in ACTIONS] for i in range(n)])
        r = ACTIONS.index("refund")
        lo, hi = 0.0, float(np.abs(self.ev).max()) * 2
        for _ in range(60):                     # search for the refund price
            price = (lo + hi) / 2
            adjusted = self.ev.copy()
            adjusted[:, r] -= price
            if (adjusted.argmax(1) == r).sum() > refund_cap:
                lo = price
            else:
                hi = price
        self.price = hi

    def choose(self, i, x, allowed):
        scores = {a: self.ev[i, ACTIONS.index(a)] - (self.price if a == "refund" else 0.0) for a in allowed}
        return max(scores, key=scores.get)


# ─────────────────────────────────────────────────────────────────────────────
# 4. The loop
# ─────────────────────────────────────────────────────────────────────────────

def run_policy(policy, data, sim, n=N_CLAIMS, refund_cap=REFUND_CAP, enforce_budget=True, progress=False):
    """For each claim: the policy picks an action, the simulator says what happened, and a
    learning policy gets the outcome back. Returns one row per claim."""
    rows, refunds, t0 = [], 0, time.time()
    for i, x in enumerate(data.contexts.iloc[:n].to_dict("records")):
        allowed = [a for a in ACTIONS if a != "refund" or not enforce_budget or refunds < refund_cap]
        action = policy.choose(i, x, allowed)
        refunds += action == "refund"
        outcome = sim.step(i, action)
        if hasattr(policy, "learn"):
            policy.learn(i, action, outcome)
        rows.append((i, action, outcome.retained, outcome.cost_usd, outcome.reward_usd, refunds))
        if progress and (i + 1) % 1_000 == 0:
            print(f"  {policy.name}: {i + 1:,} claims, {time.time() - t0:.0f}s")
    df = pd.DataFrame(rows, columns=["claim", "action", "retained", "cost_usd", "reward_usd", "refunds_used"])
    df["policy"] = policy.name
    return df


def run(data, db, n=N_CLAIMS, progress=True):
    """Every policy on the same claims with the same dice rolls. BanditDB gets a fresh campaign."""
    sim = world.Simulator(data)
    refund_cap = int(REFUND_CAP / N_CLAIMS * n)
    baselines = [Random(), FixedRule(), Oracle(sim, n, refund_cap)]
    results = {p.name: run_policy(p, data, sim, n, refund_cap) for p in baselines}

    create_campaign(db, refund_cap=refund_cap, horizon=n)
    # BanditDB keeps to the refund budget itself, so the loop doesn't enforce it.
    results["BanditDB"] = run_policy(BanditDB(db), data, sim, n, refund_cap, enforce_budget=False,
                                     progress=progress)
    return results


def summary(results, last=500):
    """Net value per policy, and its share of what the oracle got."""
    oracle = results["Oracle"]["reward_usd"]
    rows = []
    for name, df in results.items():
        r = df["reward_usd"]
        rows.append({
            "policy": name,
            "net value": r.sum(),
            "share of oracle": r.sum() / oracle.sum(),
            f"share of oracle, last {last}": r.iloc[-last:].sum() / oracle.iloc[-last:].sum(),
            "per 1,000 claims": r.sum() / len(r) * 1_000,
            "refunds": int(df["refunds_used"].iloc[-1]),
        })
    order = ["Oracle", "BanditDB", "Fixed rule", "Random"]
    return pd.DataFrame(rows).set_index("policy").reindex([o for o in order if o in results])

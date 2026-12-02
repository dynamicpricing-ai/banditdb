"""
One full experiment: every policy on the same 2,000 claims, BanditDB against its own campaign.

    from src.experiment import load_data, run
    data = load_data()
    results = run(data, db)          # {policy name: per-claim log}
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd

from . import generate_data
from .banditdb_policy import BanditDBPolicy, create_campaign
from .features import build_contexts
from .loop import run_policy
from .policies import LLMOnly, FixedRule, Oracle, Random
from .simulator import Simulator
from .world import REFUND_CAP_SHARE

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LLM_CACHE = os.path.join(DATA, "llm_cache.csv")

N_CLAIMS = 4_000
REFUND_CAP = int(REFUND_CAP_SHARE * N_CLAIMS)
CAMPAIGN_ID = "parcel_claims"
ALGORITHM = "thompson_sampling"
ALPHA = 0.2


@dataclass
class Data:
    claims: pd.DataFrame
    perception: pd.DataFrame
    truth: pd.DataFrame
    contexts: pd.DataFrame


def load_data() -> Data:
    """Read data/, generating it first if this is a fresh clone (seeded, about a second)."""
    paths = [os.path.join(DATA, f) for f in ("claims.parquet", "perception_cache.parquet", "_truth.parquet")]
    if not all(os.path.exists(p) for p in paths):
        generate_data.main()
    claims, perception, truth = (pd.read_parquet(p) for p in paths)
    return Data(claims, perception, truth, build_contexts(claims, perception))


def run(data: Data, db, n: int = N_CLAIMS, seed: int = generate_data.SEED, drift: bool = True,
        progress: bool = True) -> dict[str, pd.DataFrame]:
    sim = Simulator(data.claims, data.truth, seed=seed, drift=drift)
    ids = data.claims["claim_id"].tolist()
    cap = int(REFUND_CAP_SHARE * n)
    policies = [Random(seed), FixedRule()]
    if LLMOnly.available(LLM_CACHE):
        policies.append(LLMOnly(LLM_CACHE))
    policies.append(Oracle(sim, n, cap))
    results = {p.name: run_policy(p, data.contexts, ids, sim, n, cap) for p in policies}

    create_campaign(db, CAMPAIGN_ID, refund_cap=cap, horizon=n, algorithm=ALGORITHM, alpha=ALPHA)
    bandit = BanditDBPolicy(db, CAMPAIGN_ID)
    # BanditDB enforces the refund budget itself, so the loop does not.
    results["BanditDB"] = run_policy(bandit, data.contexts, ids, sim, n, cap, enforce_budget=False, progress=progress)
    return results


def summary(results: dict[str, pd.DataFrame], last: int = 500) -> pd.DataFrame:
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
    order = ["Oracle", "BanditDB", "LLM-only", "Fixed rule", "Random"]
    return pd.DataFrame(rows).set_index("policy").reindex([o for o in order if o in results])

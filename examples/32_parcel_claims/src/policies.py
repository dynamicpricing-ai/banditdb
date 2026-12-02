"""
The baselines BanditDB is compared with. Every policy gets the same context and the same
refund budget: once the refund budget is spent, a baseline falls back to its next choice.

    Random      picks uniformly among the allowed actions
    FixedRule   the rule a support team writes on day one
    LLMOnly     an LLM picks from the same features (cached answers, data/llm_cache.csv)
    Oracle      the ceiling: knows the hidden truth and the whole claim stream
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .world import ACTIONS


class Random:
    name = "Random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, i: int, x: dict, allowed: list[str]) -> str:
        return allowed[self.rng.integers(len(allowed))]


class FixedRule:
    """Refund if lost, specialist if angry, replacement if damaged."""
    name = "Fixed rule"
    ANGRY = 0.7

    def choose(self, i: int, x: dict, allowed: list[str]) -> str:
        if x["is_lost"] and "refund" in allowed:
            return "refund"
        if x["sentiment_anger"] > self.ANGRY:
            return "support_specialist"
        return "replacement"


class LLMOnly:
    """An LLM ranks the four actions for each claim from the same features. Answers are cached."""
    name = "LLM-only"

    def __init__(self, cache_path: str):
        df = pd.read_csv(cache_path)
        self.ranking = dict(zip(df["claim_id"], df["ranking"]))

    @staticmethod
    def available(cache_path: str) -> bool:
        return os.path.exists(cache_path)

    def choose(self, i: int, x: dict, allowed: list[str], claim_id: str = "") -> str:
        for a in self.ranking[claim_id].split(","):
            if a in allowed:
                return a
        return allowed[0]


class Oracle:
    """
    The best any policy could do: picks the action with the highest expected dollars, using
    the hidden retention model. Refunds carry a price, set once for the whole stream so the
    oracle uses exactly the refund budget, on the claims where a refund is worth the most.
    """
    name = "Oracle"

    def __init__(self, sim, n: int, refund_cap: int):
        self.sim = sim
        ev = np.array([[sim.expected_reward_usd(i, a) for a in ACTIONS] for i in range(n)])
        self.ev = ev
        r = ACTIONS.index("refund")
        lo, hi = 0.0, float(np.abs(ev).max()) * 2
        for _ in range(60):                         # bisection on the refund price
            lam = (lo + hi) / 2
            adj = ev.copy()
            adj[:, r] -= lam
            if (adj.argmax(1) == r).sum() > refund_cap:
                lo = lam
            else:
                hi = lam
        self.price = hi

    def choose(self, i: int, x: dict, allowed: list[str]) -> str:
        scores = {a: self.ev[i, ACTIONS.index(a)] - (self.price if a == "refund" else 0.0) for a in allowed}
        return max(scores, key=scores.get)

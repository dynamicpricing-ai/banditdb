"""
The hidden ground truth: what happens after a claim is resolved.

Every policy runs on the same claim stream with the same random draws (common random
numbers): claim i's customer stays if u_i < P(retained | segment, action). So when two
policies pick the same action for a claim, they get the same outcome, and differences
between policies come from their choices, not from luck.

    r = 1[retained] * LTV_12m - cost(a)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .world import (ACTIONS, COUPON_FACE_SHARE, COUPON_REDEMPTION, DRIFT_AT, DRIFT_REPLACEMENT_FACTOR,
                    REPLACEMENT_COST_SHARE, RETENTION, REWARD_MAX_USD, REWARD_MIN_USD, SPECIALIST_COST)


@dataclass
class Outcome:
    retained: bool
    cost_usd: float
    reward_usd: float

    @property
    def reward(self) -> float:
        """Reward scaled to 0..1, as BanditDB requires."""
        r = (self.reward_usd - REWARD_MIN_USD) / (REWARD_MAX_USD - REWARD_MIN_USD)
        return float(min(1.0, max(0.0, r)))


class Simulator:
    def __init__(self, claims: pd.DataFrame, truth: pd.DataFrame, seed: int = 0, drift: bool = True):
        t = truth.set_index("claim_id").loc[claims["claim_id"]]
        self.segment = t["segment"].to_numpy()
        self.ltv = claims["ltv_12m_usd"].to_numpy()
        self.order = claims["order_value_usd"].to_numpy()
        self.drift = drift
        # Its own stream: seeding it like the data generator would reuse the draws that
        # assigned each claim's segment, and tie outcomes to segments.
        rng = np.random.default_rng([seed, 0x5175])
        self.u_retain = rng.random(len(claims))
        self.u_redeem = rng.random(len(claims))

    def p_retained(self, i: int, action: str) -> float:
        p = RETENTION[self.segment[i]][ACTIONS.index(action)]
        if self.drift and action == "replacement" and i >= DRIFT_AT:
            p *= DRIFT_REPLACEMENT_FACTOR
        return p

    def cost(self, i: int, action: str, expected: bool = False) -> float:
        o = self.order[i]
        if action == "refund":
            return o
        if action == "replacement":
            return REPLACEMENT_COST_SHARE * o
        if action == "store_coupon":
            redeemed = COUPON_REDEMPTION if expected else float(self.u_redeem[i] < COUPON_REDEMPTION)
            return COUPON_FACE_SHARE * o * redeemed
        return SPECIALIST_COST

    def expected_reward_usd(self, i: int, action: str) -> float:
        return self.p_retained(i, action) * self.ltv[i] - self.cost(i, action, expected=True)

    def step(self, i: int, action: str) -> Outcome:
        retained = bool(self.u_retain[i] < self.p_retained(i, action))
        cost = self.cost(i, action)
        return Outcome(retained, cost, (self.ltv[i] if retained else 0.0) - cost)

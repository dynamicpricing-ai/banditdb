"""
BanditDB as a policy: a thin wrapper around get_intuition (predict) and record_outcome (reward).

    db = connect()                              # BANDITDB_URL / BANDITDB_API_KEY, or local Docker
    policy = BanditDBPolicy(db, refund_cap=240, horizon=2_000)
    action = policy.choose(i, context, allowed)   # get_intuition
    policy.learn(i, action, outcome)              # record_outcome
"""
from __future__ import annotations

import os

from banditdb import Client, PacingConfig, ResourceConstraint

from .features import FEATURES
from .world import ACTIONS, reward_formula

LOCAL_URL = "http://localhost:8080"


def connect() -> Client:
    """BanditDB cloud if BANDITDB_URL and BANDITDB_API_KEY are set, else a local server."""
    url = os.environ.get("BANDITDB_URL", LOCAL_URL)
    db = Client(url, api_key=os.environ.get("BANDITDB_API_KEY"))
    if not db.health():
        raise RuntimeError(
            f"No BanditDB server at {url}. Start one locally with\n"
            "    docker run -d -p 8080:8080 simeonlukov/banditdb:latest\n"
            "or set BANDITDB_URL and BANDITDB_API_KEY for BanditDB cloud (free tier: banditdb.com).")
    return db


def create_campaign(db: Client, campaign_id: str, refund_cap: int, horizon: int,
                    algorithm: str = "thompson_sampling", alpha: float = 1.0) -> None:
    """Four actions, the named context, and a refund budget BanditDB enforces itself."""
    if any(c.get("campaign_id") == campaign_id for c in db.list_campaigns()):
        db.delete_campaign(campaign_id)
    db.create_campaign(
        campaign_id,
        arms=ACTIONS,
        features=FEATURES,
        algorithm=algorithm,
        alpha=alpha,
        pacing=PacingConfig(resources=[
            ResourceConstraint(name="refunds", budget=float(refund_cap), horizon=horizon,
                               arm_costs={"refund": 1.0}),
        ]),
        metadata={"reward": reward_formula(), "data": "synthetic", "example": "32_parcel_claims"},
    )


class BanditDBPolicy:
    name = "BanditDB"

    def __init__(self, db: Client, campaign_id: str):
        self.db = db
        self.campaign_id = campaign_id
        self.pending: dict[int, str] = {}

    def choose(self, i: int, x: dict, allowed: list[str]) -> str:
        exclude = [a for a in ACTIONS if a not in allowed] or None
        arm, interaction_id = self.db.predict(self.campaign_id, x, exclude_arms=exclude)
        self.pending[i] = interaction_id
        return arm

    def learn(self, i: int, action: str, outcome) -> None:
        self.db.reward(self.pending.pop(i), outcome.reward)

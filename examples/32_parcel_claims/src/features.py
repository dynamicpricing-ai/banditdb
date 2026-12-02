"""
The context every policy sees: perception output joined with CRM fields, each scaled to 0..1.

BanditDB adds a constant 1 to the end and scales the vector to unit length, so the
campaign's context has len(FEATURES) + 1 dimensions.
"""
from __future__ import annotations

import pandas as pd

FEATURES = [
    # perception: read from the email and photo
    "is_lost",            # damage_type == "lost"
    "severity",           # 0 = no visible damage, 1 = destroyed or lost
    "sentiment_anger",    # 0 = calm, 1 = furious
    "fraud_signal",       # 0 = none, 1 = strong
    # CRM: from the merchant's own systems
    "ltv_12m",            # expected 12-month spend / $2,500
    "tenure",             # months as a customer / 72
    "order_value",        # order value / $900
    "prior_claims",       # prior claims / 5
    # value at stake: LTV times each signal, so a linear model can learn that a signal
    # matters more for a customer who is worth more
    "ltv_x_lost",
    "ltv_x_severity",
    "ltv_x_anger",
    "ltv_x_fraud",
    "ltv_x_tenure",
]

SCALE = {"ltv_12m_usd": 2_500.0, "tenure_months": 72.0, "order_value_usd": 900.0, "prior_claims": 5.0}


def build_contexts(claims: pd.DataFrame, perception: pd.DataFrame) -> pd.DataFrame:
    """One row per claim, one column per feature in FEATURES, in claim order."""
    p = perception.set_index("claim_id").loc[claims["claim_id"]].reset_index(drop=True)
    c = claims.reset_index(drop=True)
    ctx = pd.DataFrame({
        "is_lost": (p["damage_type"] == "lost").astype(float),
        "severity": p["severity"],
        "sentiment_anger": p["sentiment_anger"],
        "fraud_signal": p["fraud_signal"],
        "ltv_12m": c["ltv_12m_usd"] / SCALE["ltv_12m_usd"],
        "tenure": c["tenure_months"] / SCALE["tenure_months"],
        "order_value": c["order_value_usd"] / SCALE["order_value_usd"],
        "prior_claims": c["prior_claims"] / SCALE["prior_claims"],
    })
    for f in ("is_lost", "severity", "sentiment_anger", "fraud_signal", "tenure"):
        short = {"is_lost": "lost", "sentiment_anger": "anger", "fraud_signal": "fraud"}.get(f, f)
        ctx[f"ltv_x_{short}"] = ctx["ltv_12m"] * ctx[f]
    return ctx.clip(0.0, 1.0)[FEATURES]

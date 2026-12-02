"""
Why it chose that: the value of each action per segment, estimated from the decision log alone.

The log is what BanditDB keeps for every decision: the context, the action and the reward.
The hidden truth is not used. Segments here are rules a support lead could write on the
observable fields, not the simulator's hidden labels.

Estimator: doubly robust. An outcome model per action predicts each claim's reward under
every action; the claims that actually got the action correct it, weighted by 1 / P(action)
in their segment and time window. Thompson Sampling randomises every choice, so each action
keeps a non-zero chance; the weights undo the policy's preference for the actions it
already likes, and the outcome model covers what the weights miss. Intervals come from a
bootstrap over claims, refitting the outcome models each time.

For a production campaign, the BanditDB console runs the same kind of analysis on the
exported decision log (the causal report), with doubly-robust estimators.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .world import ACTIONS

FIXED_RULE_CHOICE = {                 # what the fixed rule does in each observable segment
    "Fraud flag": "replacement",
    "Lost parcel": "refund",
    "Angry, high order value": "support_specialist",
    "High-LTV repeat buyer": "replacement",
    "New customer, small order": "replacement",
    "Minor damage": "replacement",
}


def observable_segment(ctx: pd.DataFrame) -> pd.Series:
    """Rules on the context a support lead could write. First match wins."""
    order_usd = ctx["order_value"] * 900
    ltv_usd = ctx["ltv_12m"] * 2_500
    tenure = ctx["tenure"] * 72
    conds = [
        ctx["fraud_signal"] > 0.5,
        ctx["is_lost"] == 1,
        (ctx["sentiment_anger"] > 0.75) & (order_usd > 150),
        (ltv_usd > 900) & (tenure >= 18),
        (tenure <= 4) & (order_usd < 60),
        ctx["severity"] < 0.45,
    ]
    return pd.Series(np.select(conds, list(FIXED_RULE_CHOICE), default="Other"), index=ctx.index)


def _dr_scores(X: np.ndarray, r: np.ndarray, a: np.ndarray, stratum: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """
    Doubly-robust score per claim and action:
        G_a = mu_a(x) + 1[A = a] * (r - mu_a(x)) / p(a | stratum)
    mu_a is a ridge regression of the reward on the context, fit on the claims that got a.
    p is the action's share within the claim's stratum (segment x time window), floored at 5%.
    """
    Z = np.hstack([X, np.ones((len(X), 1))])
    G = np.zeros((len(X), len(ACTIONS)))
    for k, act in enumerate(ACTIONS):
        m = a == act
        if m.sum() < 5:
            G[:, k] = np.nan
            continue
        theta = np.linalg.solve(Z[m].T @ Z[m] + ridge * np.eye(Z.shape[1]), Z[m].T @ r[m])
        mu = Z @ theta
        p = pd.Series(m).groupby(stratum).transform("mean").to_numpy().clip(0.05, 1.0)
        G[:, k] = mu + m * (r - mu) / p
    return G


def segment_effects(log: pd.DataFrame, ctx: pd.DataFrame, window: int = 500, n_boot: int = 200,
                    min_tried: int = 25, seed: int = 0) -> pd.DataFrame:
    """
    log: claim, action, reward_usd (one policy's run). Returns, per observable segment and
    action, the estimated net value per claim with a 95% bootstrap interval (the outcome
    models are refit on every resample). Actions tried fewer than min_tried times in a
    segment get no estimate: the log cannot say much about them.
    """
    claims = log["claim"].to_numpy()
    c = ctx.iloc[claims]
    X = c.to_numpy()
    seg = observable_segment(c).to_numpy()
    r = log["reward_usd"].to_numpy()
    a = log["action"].to_numpy()
    stratum = np.char.add(seg.astype(str), (claims // window).astype(str))
    segs = [s for s in FIXED_RULE_CHOICE if (seg == s).sum() >= 30]

    def estimate(idx):
        G = _dr_scores(X[idx], r[idx], a[idx], stratum[idx])
        return np.array([G[seg[idx] == s].mean(0) for s in segs])

    point = estimate(np.arange(len(r)))
    rng = np.random.default_rng(seed)
    boots = np.array([estimate(rng.integers(len(r), size=len(r))) for _ in range(n_boot)])
    rows = []
    for i, s in enumerate(segs):
        m = seg == s
        for j, act in enumerate(ACTIONS):
            tried = int((a[m] == act).sum())
            ok = tried >= min_tried
            lo, hi = np.nanpercentile(boots[:, i, j], [2.5, 97.5]) if ok else (np.nan, np.nan)
            rows.append(dict(segment=s, action=act, claims=int(m.sum()), tried=tried,
                             value_usd=point[i, j] if ok else np.nan, lo_usd=lo, hi_usd=hi,
                             fixed_rule_choice=FIXED_RULE_CHOICE[s]))
    return pd.DataFrame(rows)

"""
charts.py: the six charts in the video, and the estimate behind chart 5.

    import charts
    charts.cumulative_reward(results)        # 1. net value over time, per policy
    charts.action_mix(results["BanditDB"])   # 2. what BanditDB chose over time
    charts.segment_heatmap(...)              # 3. what it chose for each kind of customer
    charts.refund_budget(results, cap)       # 4. refunds against the budget
    charts.why_it_chose(segment_values(...)) # 5. value of each action per segment, from the log alone
    charts.drift_window(results)             # 6. before and after replacements slow down

A policy or an action keeps the same color in every chart. Lines are labelled at their
right end, so you never need the color alone to tell them apart.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from world import ACTIONS, BEST_ACTION, DRIFT_AT

TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
POLICY_COLORS = {"BanditDB": "#257de0", "Fixed rule": "#f47230", "Random": "#9c9c9c", "Oracle": TEXT}
ACTION_COLORS = dict(zip(ACTIONS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
ACTION_LABELS = {"refund": "Refund", "replacement": "Replacement", "store_coupon": "Store coupon",
                 "support_specialist": "Support specialist"}
SEGMENT_LABELS = {
    "high_ltv_repeat_damaged": "High-LTV repeat buyer, damaged",
    "new_low_value": "New customer, low order value",
    "lost_parcel": "Lost parcel",
    "high_value_angry": "High value, angry",
    "fraud_signal": "Fraud signal",
    "mid_tier_minor_damage": "Mid-tier, minor damage",
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False,
})


def _usd(x, _=None):
    return f"${x / 1e6:.1f}M" if abs(x) >= 1e6 else f"${x / 1e3:.0f}k"


def _label_end(ax, x, y, text, color):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=10)
    ax.plot([x], [y], "o", ms=5, color=color)


def _drift_marker(ax):
    ax.axvline(DRIFT_AT, color=TEXT_2, lw=1, ls=":")
    ax.annotate("replacements slow down", (DRIFT_AT, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", va="top", color=TEXT_2, fontsize=9)


def cumulative_reward(results: dict[str, pd.DataFrame], drift: bool = True):
    """Chart 1: cumulative net value per policy; the oracle is the dashed ceiling."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for name, df in results.items():
        y = df["reward_usd"].cumsum().to_numpy()
        x = np.arange(1, len(y) + 1)
        ls = "--" if name == "Oracle" else "-"
        ax.plot(x, y, ls, color=POLICY_COLORS[name], lw=1.5 if name == "Oracle" else 2)
        _label_end(ax, x[-1], y[-1], name, POLICY_COLORS[name])
    if drift:
        _drift_marker(ax)
    ax.yaxis.set_major_formatter(_usd)
    ax.set_xlabel("claims processed")
    ax.set_ylabel("net value (retained 12-month spend − cost)")
    ax.set_title("Cumulative net value: BanditDB learns and pulls ahead")
    ax.set_xlim(0, len(y) * 1.13)
    fig.tight_layout()
    return fig


def action_mix(df: pd.DataFrame, window: int = 100, drift: bool = True):
    """Chart 2: BanditDB's action mix in rolling windows, stacked to 100%."""
    shares = pd.get_dummies(df["action"]).reindex(columns=ACTIONS, fill_value=0).astype(float)
    shares = shares.rolling(window, min_periods=window).mean().dropna()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.stackplot(shares.index + 1, [shares[a] for a in ACTIONS], colors=[ACTION_COLORS[a] for a in ACTIONS],
                 labels=[ACTION_LABELS[a] for a in ACTIONS], edgecolor=SURFACE, linewidth=1)
    if drift:
        _drift_marker(ax)
    ax.set_ylim(0, 1)
    ax.set_xlim(shares.index[0] + 1, shares.index[-1] + 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("claims processed")
    ax.set_ylabel(f"share of the last {window} claims")
    ax.set_title("BanditDB's choices: from exploring to choosing")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(False)
    fig.tight_layout()
    return fig


def segment_heatmap(df: pd.DataFrame, segments: np.ndarray, start: int, end: int):
    """Chart 3: BanditDB's choice share per hidden segment; the true best action is outlined."""
    d = pd.DataFrame({"segment": segments[start:end], "action": df["action"].iloc[start:end].to_numpy()})
    share = pd.crosstab(d["segment"], d["action"], normalize="index").reindex(
        index=list(SEGMENT_LABELS), columns=ACTIONS, fill_value=0.0)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for r, seg in enumerate(share.index):
        for c, a in enumerate(ACTIONS):
            v = share.iloc[r, c]
            ax.text(c, r, f"{v:.0%}", ha="center", va="center", fontsize=10, color=SURFACE if v > 0.55 else TEXT)
        c = ACTIONS.index(BEST_ACTION[seg])
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec=TEXT, lw=2.5))
    ax.set_xticks(range(len(ACTIONS)), [ACTION_LABELS[a] for a in ACTIONS])
    ax.set_yticks(range(len(share)), [SEGMENT_LABELS[s] for s in share.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"What BanditDB chose per hidden segment, claims {start:,}–{end:,}")
    ax.set_xlabel("outlined: the true best action, which BanditDB never saw", color=TEXT_2)
    fig.tight_layout()
    return fig


def refund_budget(results: dict[str, pd.DataFrame], cap: int):
    """Chart 4: refunds used against the cap, and the even-pacing line."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    n = len(next(iter(results.values())))
    x = np.arange(1, n + 1)
    ax.plot(x, cap * x / n, ":", color=TEXT_2, lw=1.5)
    _label_end(ax, n, cap, f"cap: {cap} refunds", TEXT_2)
    for name in ("BanditDB", "Fixed rule"):
        if name in results:
            y = results[name]["refunds_used"].to_numpy()
            ax.plot(x, y, color=POLICY_COLORS[name])
            hit = np.argmax(y >= cap) if (y >= cap).any() else None
            if hit is not None and name != "BanditDB":
                ax.annotate(f"{name}: cap hit at claim {hit + 1:,}", (hit + 1, cap), xytext=(0, 12),
                            textcoords="offset points", ha="center", color=TEXT, fontsize=10)
            else:
                _label_end(ax, n, y[-1], name, POLICY_COLORS[name])
    ax.set_xlim(0, n * 1.18)
    ax.set_ylim(0, cap * 1.25)
    ax.set_xlabel("claims processed")
    ax.set_ylabel("refunds used")
    ax.set_title("Refund budget: BanditDB paces itself, the rule runs out")
    fig.tight_layout()
    return fig


def why_it_chose(effects: pd.DataFrame):
    """Chart 5: estimated net value per claim of each action, per segment, with 95% intervals.
    The fixed rule's choice is hatched; actions the log has too little data on are left out."""
    segs = list(dict.fromkeys(effects["segment"]))
    fig, axes = plt.subplots(1, len(segs), figsize=(13, 4.6), sharey=True)
    for ax, seg in zip(np.atleast_1d(axes), segs):
        e = effects[effects["segment"] == seg].set_index("action").reindex(ACTIONS)
        y = e["value_usd"].to_numpy()
        err = np.vstack([y - e["lo_usd"].to_numpy(), e["hi_usd"].to_numpy() - y])
        bars = ax.bar(range(len(ACTIONS)), np.nan_to_num(y), color=[ACTION_COLORS[a] for a in ACTIONS],
                      width=0.7, yerr=np.nan_to_num(err), ecolor=TEXT_2, capsize=3, edgecolor=SURFACE, linewidth=2)
        for k, a in enumerate(ACTIONS):
            if np.isnan(y[k]):
                ax.text(k, 0, "too few\ntries", ha="center", va="bottom", fontsize=7, color=TEXT_2)
            if a == e["fixed_rule_choice"].iloc[0]:
                bars[k].set_hatch("///")
        ax.axhline(0, color=TEXT_2, lw=1)
        ax.set_xticks(range(len(ACTIONS)), [ACTION_LABELS[a].split()[0] for a in ACTIONS], rotation=45, ha="right")
        ax.set_title(seg, fontsize=10, loc="center")
        ax.grid(axis="x", visible=False)
    first = np.atleast_1d(axes)[0]
    first.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    first.set_ylabel("estimated net value per claim")
    fig.suptitle("Why it chose that: estimated value of each action, per segment (95% intervals; hatched = the fixed rule)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    return fig


def drift_window(results: dict[str, pd.DataFrame], window: int = 200, around: tuple[int, int] | None = None):
    """Chart 6: rolling net value per claim around the drift."""
    n = len(next(iter(results.values())))
    around = around or (max(window, DRIFT_AT - 1_000), n)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for name in ("Oracle", "BanditDB", "Fixed rule"):
        if name not in results:
            continue
        y = results[name]["reward_usd"].rolling(window).mean()
        y = y.iloc[around[0]:around[1]]
        ls = "--" if name == "Oracle" else "-"
        ax.plot(y.index + 1, y.to_numpy(), ls, color=POLICY_COLORS[name], lw=1.5 if name == "Oracle" else 2)
        _label_end(ax, y.index[-1] + 1, y.iloc[-1], name, POLICY_COLORS[name])
    _drift_marker(ax)
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.set_xlim(around[0], around[1] * 1.08)
    ax.set_xlabel("claims processed")
    ax.set_ylabel(f"net value per claim (last {window} claims)")
    ax.set_title("When replacements slow down, BanditDB adapts; the rule does not")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# The estimate behind chart 5: what each action is worth for each kind of customer,
# from BanditDB's decision log alone (context, action, reward). The hidden truth is not
# used, and the segments are rules a support lead could write on the visible fields.
#
# How: a "doubly robust" estimate. A simple model per action predicts each claim's reward
# under every action; the claims that really got that action correct the model, weighted
# by how rarely the action was picked in their segment. Thompson Sampling gives every
# action some chance, which is what makes this work. Intervals come from resampling the
# claims 200 times. The BanditDB console runs this kind of analysis on a real campaign
# (the causal report).
# ─────────────────────────────────────────────────────────────────────────────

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


def segment_values(log: pd.DataFrame, ctx: pd.DataFrame, window: int = 500, n_boot: int = 200,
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

"""
The hidden world: who files claims, what each resolution costs, and who stays.

Everything a policy may see is in the claim (CRM fields, the email, perception output).
The segment label and the retention probabilities are hidden. Policies never import
SEGMENTS or RETENTION; only the simulator and the evaluation charts do.

All data is synthetic.
"""
from __future__ import annotations

ACTIONS = ["refund", "replacement", "store_coupon", "support_specialist"]

# Segment -> share of claims, and the ranges its observable fields are drawn from.
#   ltv_12m        expected spend over the next 12 months if the customer stays, $
#   tenure         months as a customer
#   order          value of the order in the claim, $
#   prior          prior claims
#   damage         probabilities of none / minor / major / lost
#   anger          true anger in the email, 0..1
#   fraud          true probability the claim is fraudulent signal strength, 0..1
SEGMENTS = {
    "high_ltv_repeat_damaged": dict(share=0.20, ltv_12m=(900, 2500), tenure=(18, 72), order=(60, 250),
                                    prior=(0, 1), damage=(0, .45, .55, 0), anger=(.10, .65), fraud=(.0, .15)),
    "new_low_value":           dict(share=0.30, ltv_12m=(40, 220), tenure=(0, 4), order=(15, 60),
                                    prior=(0, 0), damage=(0, .55, .45, 0), anger=(.10, .65), fraud=(.0, .20)),
    "lost_parcel":             dict(share=0.15, ltv_12m=(80, 1500), tenure=(1, 60), order=(30, 220),
                                    prior=(0, 1), damage=(0, 0, 0, 1), anger=(.30, .80), fraud=(.0, .20)),
    "high_value_angry":        dict(share=0.10, ltv_12m=(700, 2200), tenure=(6, 48), order=(150, 420),
                                    prior=(0, 2), damage=(0, .25, .75, 0), anger=(.78, 1.0), fraud=(.0, .15)),
    "fraud_signal":            dict(share=0.10, ltv_12m=(20, 200), tenure=(0, 6), order=(300, 900),
                                    prior=(2, 5), damage=(.10, .10, .80, 0), anger=(.20, .70), fraud=(.55, .95)),
    "mid_tier_minor_damage":   dict(share=0.15, ltv_12m=(400, 1200), tenure=(6, 36), order=(40, 140),
                                    prior=(0, 1), damage=(.05, .95, 0, 0), anger=(.05, .45), fraud=(.0, .15)),
}

# P(customer is still buying 12 months later | segment, action). Hidden.
RETENTION = {
    #                          refund  replacement  coupon  specialist
    "high_ltv_repeat_damaged": (0.50,   0.90,        0.40,   0.55),
    "new_low_value":           (0.40,   0.34,        0.62,   0.36),
    "lost_parcel":             (0.78,   0.30,        0.22,   0.46),
    "high_value_angry":        (0.45,   0.40,        0.18,   0.86),
    "fraud_signal":            (0.05,   0.05,        0.05,   0.05),
    "mid_tier_minor_damage":   (0.60,   0.58,        0.74,   0.58),
}

BEST_ACTION = {
    "high_ltv_repeat_damaged": "replacement",
    "new_low_value": "store_coupon",
    "lost_parcel": "refund",
    "high_value_angry": "support_specialist",
    "fraud_signal": "support_specialist",
    "mid_tier_minor_damage": "store_coupon",
}

# What each action costs the merchant.
REPLACEMENT_COST_SHARE = 0.55     # COGS + reshipping, share of order value
COUPON_FACE_SHARE = 0.20          # coupon face value, share of order value
COUPON_REDEMPTION = 0.60          # share of coupons that get redeemed
SPECIALIST_COST = 12.0            # handling time, $ flat

# Drift (section 11): from this claim on, a carrier stock-out makes replacements slow,
# and the retention a replacement buys halves for every segment.
DRIFT_AT = 2_500
DRIFT_REPLACEMENT_FACTOR = 0.5

# The refund budget: refunds for at most 12% of the claims in the run.
REFUND_CAP_SHARE = 0.12

# Reward scaling for the bandit: raw dollars mapped to 0..1.
REWARD_MIN_USD = -1_000.0
REWARD_MAX_USD = 2_600.0


def reward_formula() -> str:
    return "reward = 1[retained] * LTV_12m - cost(action)      (dollars; scaled to 0..1 for BanditDB)"

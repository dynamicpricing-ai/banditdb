"""
world.py: the fake online store.

Everything here is synthetic. It makes 5,000 parcel claims (customer, email, photo, CRM
fields), and it decides what happens after each claim is resolved: does the customer stay,
and what did the resolution cost? What Jev read from each email and photo is in
perception.csv (made by jev.py).

    import world
    data = world.load()            # claims, what Jev read, contexts, hidden truth
    sim = world.Simulator(data)    # sim.step(i, "refund") -> Outcome(retained, cost_usd, reward_usd)

The file, top to bottom:
    1. The rules of the world (hidden from every policy except the oracle)
    2. Making the claims
    3. The context: the numbers a policy sees for each claim
    4. The simulator: what happens after an action
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# 1. The rules of the world
# ─────────────────────────────────────────────────────────────────────────────

ACTIONS = ["refund", "replacement", "store_coupon", "support_specialist"]

# Six kinds of customer. Each row: share of claims, and the ranges their fields come from.
#   ltv_12m  expected spend over the next 12 months if the customer stays, $
#   tenure   months as a customer        order  value of the order, $
#   prior    prior claims                damage chances of none / minor / major / lost
#   anger    how angry the email is      fraud  how strong the fraud signal is (both 0..1)
SEGMENTS = {
    "high_ltv_repeat_damaged": dict(share=0.20, ltv_12m=(900, 2500), tenure=(18, 72), order=(60, 250),
                                    prior=(0, 1), damage=(0, .45, .55, 0), anger=(.10, .65), fraud=(.0, .15)),
    "new_low_value":           dict(share=0.30, ltv_12m=(40, 220), tenure=(0, 4), order=(15, 60),
                                    prior=(0, 0), damage=(0, .55, .45, 0), anger=(.10, .65), fraud=(.0, .20)),
    "lost_parcel":             dict(share=0.15, ltv_12m=(80, 1500), tenure=(1, 60), order=(30, 220),
                                    prior=(0, 1), damage=(0, 0, 0, 1), anger=(.10, .95), fraud=(.0, .20)),
    "high_value_angry":        dict(share=0.10, ltv_12m=(700, 2200), tenure=(6, 48), order=(150, 420),
                                    prior=(0, 2), damage=(0, .25, .75, 0), anger=(.78, 1.0), fraud=(.0, .15)),
    "fraud_signal":            dict(share=0.10, ltv_12m=(20, 200), tenure=(0, 6), order=(300, 900),
                                    prior=(2, 5), damage=(.10, .10, .40, .40), anger=(.15, .95), fraud=(.55, .95)),
    "mid_tier_minor_damage":   dict(share=0.15, ltv_12m=(400, 1200), tenure=(6, 36), order=(40, 140),
                                    prior=(0, 1), damage=(.05, .95, 0, 0), anger=(.05, .85), fraud=(.0, .15)),
}

# The chance the customer is still buying 12 months later, per kind of customer and action.
RETENTION = {
    #                          refund  replacement  coupon  specialist
    "high_ltv_repeat_damaged": (0.50,   0.90,        0.40,   0.55),
    "new_low_value":           (0.40,   0.34,        0.62,   0.36),
    "lost_parcel":             (0.78,   0.30,        0.22,   0.46),
    "high_value_angry":        (0.45,   0.40,        0.18,   0.86),
    "fraud_signal":            (0.05,   0.05,        0.05,   0.05),
    "mid_tier_minor_damage":   (0.60,   0.58,        0.74,   0.58),
}

# The best action for most customers of each kind (outlined in chart 3).
BEST_ACTION = {
    "high_ltv_repeat_damaged": "replacement",
    "new_low_value": "store_coupon",
    "lost_parcel": "refund",
    "high_value_angry": "support_specialist",
    "fraud_signal": "support_specialist",
    "mid_tier_minor_damage": "store_coupon",
}

# What each action costs the store.
REPLACEMENT_COST_SHARE = 0.55     # goods + reshipping, share of the order value
COUPON_FACE_SHARE = 0.20          # coupon value, share of the order value
COUPON_REDEMPTION = 0.60          # share of coupons that get used
SPECIALIST_COST = 12.0            # a specialist's time, $

# From this claim on, a carrier stock-out makes replacements slow, and the chance a
# replacement keeps the customer halves. Nobody tells the policies.
DRIFT_AT = 2_500
DRIFT_REPLACEMENT_FACTOR = 0.5

# BanditDB wants rewards between 0 and 1, so dollars are mapped from this range.
REWARD_MIN_USD = -1_000.0
REWARD_MAX_USD = 2_600.0


def reward_formula() -> str:
    return "reward = 1[retained] * LTV_12m - cost(action)      (dollars; scaled to 0..1 for BanditDB)"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Making the claims
# ─────────────────────────────────────────────────────────────────────────────

SEED = 32
N_CLAIMS = 5_000
DAMAGE = ["none", "minor", "major", "lost"]

FIRST = ["Maya", "Leo", "Priya", "Tom", "Aisha", "Jonas", "Elena", "Sam", "Noor", "Diego",
         "Hana", "Felix", "Zoe", "Omar", "Ivy", "Marek", "Lina", "Ben", "Chloe", "Ravi"]
ITEMS = ["espresso machine", "desk lamp", "headset", "blender", "smartwatch", "electric kettle",
         "ceramic vase", "monitor stand", "office chair", "cookware set", "phone case",
         "backpack", "winter jacket", "yoga mat", "board game"]

# Some emails mention a feature ("won't turn on", "leaking", "wheels"). Those only get items
# that have it, so nobody writes that their yoga mat won't turn on.
ELECTRIC = ["espresso machine", "desk lamp", "headset", "blender", "smartwatch", "electric kettle"]
HARD = ELECTRIC + ["ceramic vase", "monitor stand", "office chair", "cookware set", "phone case", "board game"]
ITEMS_FOR = [  # (words in the email, items that fit), most telling first
    (r"screen|(cracked|shattered|broken) display|display (is|was|flickers)", ["smartwatch", "espresso machine"]),
    (r"turns? on|turned on|power|switch(es|ed)? on|plug|batter|charg|boot|start|flicker"
     r"|button|motor|outlet|cable|heat|light up", ELECTRIC),
    (r"leak|spill|water", ["espresso machine", "blender", "electric kettle"]),
    (r"wheel|\blegs?\b|bolt|screw|assembl|drawer|caster|recline|height", ["office chair", "monitor stand"]),
    (r"strap|buckle", ["smartwatch", "headset", "backpack"]),
    (r"zip|stitch|sole|fabric|lining", ["backpack", "winter jacket", "yoga mat"]),
    (r"hinge", ["desk lamp", "headset", "espresso machine"]),
    (r"\blid\b|latch", ["espresso machine", "blender", "electric kettle", "cookware set", "board game"]),
    (r"bent|warped|fit together|won.t close|will not close", ["desk lamp", "headset", "smartwatch",
                        "espresso machine", "monitor stand", "office chair"]),
    (r"glass|shatter", ["espresso machine", "desk lamp", "blender", "smartwatch", "electric kettle",
                        "ceramic vase", "cookware set", "phone case"]),
    (r"\bworks?\b|working|functional|function|operat", ELECTRIC + ["office chair", "monitor stand"]),
    (r"crack|dent|chip|scratch|scuff|broken|snapped|casing|frame|base|panel|handle", HARD),
]


def items_for(text: str) -> list[str]:
    """The items a template's details fit. Each matching rule narrows the list, unless it
    would leave nothing."""
    fit = ITEMS
    for pattern, items in ITEMS_FOR:
        if re.search(pattern, text.lower()):
            narrower = [i for i in fit if i in items]
            fit = narrower or fit
    return fit

# The emails: 384 templates in emails.jsonl, 12 for each mix of damage, tone and fraud.
# Each claim gets one that matches its hidden truth, with {name}, {item} and {order_id} filled in.
EMAILS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emails.jsonl")


def tone_of(anger: float) -> str:
    if anger < 0.30:
        return "calm"
    if anger < 0.55:
        return "mild"
    if anger < 0.78:
        return "annoyed"
    return "furious"


# Some emails say something about the photo. The photo has to agree with them.
NO_PHOTO = (r"can.?t (send|provide|supply|share) (a |any )?(photo|picture)|cannot (send|provide|supply|share) "
            r"(a |any )?(photo|picture|evidence)|no photos?\b|don.?t have (any )?photos|threw|discarded|disposed"
            r"|recycled|tossed|no longer have the (box|parcel)|box is gone|packaging is gone|gone out with the rubbish")
BOX_LOOKED_FINE = r"box looked fine|box was fine|outer box (was|looked) (fine|intact)|packaging (was|looked) (fine|intact)"


def photo_for(text: str, damage: str) -> str | None:
    """Which photo set a claim gets: its true damage, unless the email rules that out."""
    if damage == "lost" or re.search(NO_PHOTO, text.lower()):
        return None
    if damage == "major" and re.search(BOX_LOOKED_FINE, text.lower()):
        return "none"                          # broken inside, box fine
    return damage


def write_emails(damage, anger, fraud, seed: int = SEED) -> list[str]:
    templates = pd.read_json(EMAILS, lines=True).groupby(["damage", "tone", "fraud"])["text"].apply(list)
    rng = np.random.default_rng([seed, 0xE4A1])      # its own random stream, just for the wording
    emails = []
    for d, a, f in zip(damage, anger, fraud):
        options = templates[(d, tone_of(a), "yes" if f > 0.5 else "no")]
        text = options[rng.integers(len(options))]
        fit = items_for(text)
        emails.append(text.replace("{name}", FIRST[rng.integers(len(FIRST))])
                          .replace("{item}", fit[rng.integers(len(fit))])
                          .replace("{order_id}", f"A-{rng.integers(10_000, 100_000)}"))
    return emails


def generate(seed: int = SEED, n: int = N_CLAIMS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns two tables, one row per claim, both built from the same seed:
        claims      what the support team has: the email, the photo and the CRM fields
        truth       the hidden kind of customer; only the simulator and the charts use it
    """
    rng = np.random.default_rng(seed)
    names = list(SEGMENTS)
    shares = np.array([SEGMENTS[s]["share"] for s in names])
    seg = rng.choice(len(names), size=n, p=shares / shares.sum())

    cols = {k: np.zeros(n) for k in ["ltv_12m_usd", "tenure_months", "order_value_usd", "prior_claims",
                                     "true_anger", "true_fraud"]}
    damage = np.empty(n, dtype=object)
    for i, s in enumerate(names):
        m = seg == i
        k = int(m.sum())
        p = SEGMENTS[s]
        cols["ltv_12m_usd"][m] = rng.uniform(*p["ltv_12m"], k)
        cols["tenure_months"][m] = rng.integers(p["tenure"][0], p["tenure"][1] + 1, k)
        cols["order_value_usd"][m] = rng.uniform(*p["order"], k)
        cols["prior_claims"][m] = rng.integers(p["prior"][0], p["prior"][1] + 1, k)
        cols["true_anger"][m] = rng.uniform(*p["anger"], k)
        cols["true_fraud"][m] = rng.uniform(*p["fraud"], k)
        damage[m] = rng.choice(DAMAGE, size=k, p=p["damage"])

    claim_id = [f"CLM-{100000 + i}" for i in range(n)]
    emails = write_emails(damage, cols["true_anger"], cols["true_fraud"], seed)
    # The photo shows the true damage (drawn by dev/make_photos.py), unless the email rules it
    # out: lost parcels and "I threw the box away" have none, "box looked fine" gets an intact box.
    photos = []
    for d, text in zip(damage, emails):
        k = rng.integers(50) % 10 if d != "lost" else None
        kind = photo_for(text, d)
        photos.append(None if kind is None else f"images/{kind}_{k:02d}.jpg")

    claims = pd.DataFrame({
        "claim_id": claim_id,
        "email_text": emails,
        "image_ref": photos,
        "ltv_12m_usd": cols["ltv_12m_usd"].round(2),
        "tenure_months": cols["tenure_months"].astype(int),
        "order_value_usd": cols["order_value_usd"].round(2),
        "prior_claims": cols["prior_claims"].astype(int),
    })

    truth = pd.DataFrame({"claim_id": claim_id, "segment": [names[i] for i in seg], "true_damage": damage,
                          "true_anger": cols["true_anger"].round(3), "true_fraud": cols["true_fraud"].round(3)})
    return claims, truth


# ─────────────────────────────────────────────────────────────────────────────
# 3. The context: the numbers a policy sees, each scaled to 0..1
# ─────────────────────────────────────────────────────────────────────────────

FEATURES = [
    # read from the email and photo
    "is_lost",            # 1 if the parcel never arrived
    "severity",           # 0 = no damage, 1 = destroyed or lost
    "sentiment_anger",    # 0 = calm, 1 = furious
    "fraud_signal",       # 0 = none, 1 = strong
    # from the store's CRM
    "ltv_12m",            # expected 12-month spend / $2,500
    "tenure",             # months as a customer / 72
    "order_value",        # order value / $900
    "prior_claims",       # prior claims / 5
    # "value at stake": customer value times each signal, so BanditDB can learn that
    # anger or damage matters more for a customer who is worth more
    "ltv_x_lost",
    "ltv_x_severity",
    "ltv_x_anger",
    "ltv_x_fraud",
    "ltv_x_tenure",
]


def build_contexts(claims: pd.DataFrame, perception: pd.DataFrame) -> pd.DataFrame:
    """One row per claim, one column per name in FEATURES."""
    p = perception.set_index("claim_id").loc[claims["claim_id"]].reset_index(drop=True)
    c = claims.reset_index(drop=True)
    ctx = pd.DataFrame({
        "is_lost": (p["damage_type"] == "lost").astype(float),
        "severity": p["severity"],
        "sentiment_anger": p["sentiment_anger"],
        "fraud_signal": p["fraud_signal"],
        "ltv_12m": c["ltv_12m_usd"] / 2_500,
        "tenure": c["tenure_months"] / 72,
        "order_value": c["order_value_usd"] / 900,
        "prior_claims": c["prior_claims"] / 5,
    })
    ctx["ltv_x_lost"] = ctx["ltv_12m"] * ctx["is_lost"]
    ctx["ltv_x_severity"] = ctx["ltv_12m"] * ctx["severity"]
    ctx["ltv_x_anger"] = ctx["ltv_12m"] * ctx["sentiment_anger"]
    ctx["ltv_x_fraud"] = ctx["ltv_12m"] * ctx["fraud_signal"]
    ctx["ltv_x_tenure"] = ctx["ltv_12m"] * ctx["tenure"]
    return ctx.clip(0.0, 1.0)[FEATURES]


@dataclass
class Data:
    claims: pd.DataFrame
    perception: pd.DataFrame
    contexts: pd.DataFrame
    truth: pd.DataFrame


PERCEPTION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "perception.csv")


def load() -> Data:
    """Everything the notebook needs. Claims are built fresh from the seed (about a second);
    Jev's readings come from perception.csv."""
    claims, truth = generate()
    perception = pd.read_csv(PERCEPTION)
    return Data(claims, perception, build_contexts(claims, perception), truth)


# ─────────────────────────────────────────────────────────────────────────────
# 4. The simulator: what happens after an action
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Outcome:
    retained: bool        # is the customer still buying 12 months later?
    cost_usd: float       # what the action cost the store
    reward_usd: float     # retained 12-month spend minus the cost

    @property
    def reward(self) -> float:
        """The same reward scaled to 0..1, which is what BanditDB takes."""
        r = (self.reward_usd - REWARD_MIN_USD) / (REWARD_MAX_USD - REWARD_MIN_USD)
        return float(min(1.0, max(0.0, r)))


class Simulator:
    """
    Every policy gets the same dice rolls: claim i's customer stays if roll_i is below the
    chance for their kind and the chosen action. So two policies that pick the same action
    for a claim get the same outcome, and any difference between them comes from their
    choices, not from luck.
    """

    def __init__(self, data: Data, seed: int = SEED, drift: bool = True):
        t = data.truth.set_index("claim_id").loc[data.claims["claim_id"]]
        self.segment = t["segment"].to_numpy()
        self.ltv = data.claims["ltv_12m_usd"].to_numpy()
        self.order = data.claims["order_value_usd"].to_numpy()
        self.drift = drift
        # A separate random stream from the claim generator, so outcomes don't repeat
        # the rolls that decided each customer's kind.
        rng = np.random.default_rng([seed, 0x5175])
        self.u_retain = rng.random(len(self.ltv))
        self.u_redeem = rng.random(len(self.ltv))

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
            used = COUPON_REDEMPTION if expected else float(self.u_redeem[i] < COUPON_REDEMPTION)
            return COUPON_FACE_SHARE * o * used
        return SPECIALIST_COST

    def expected_reward_usd(self, i: int, action: str) -> float:
        return self.p_retained(i, action) * self.ltv[i] - self.cost(i, action, expected=True)

    def step(self, i: int, action: str) -> Outcome:
        retained = bool(self.u_retain[i] < self.p_retained(i, action))
        cost = self.cost(i, action)
        return Outcome(retained, cost, (self.ltv[i] if retained else 0.0) - cost)

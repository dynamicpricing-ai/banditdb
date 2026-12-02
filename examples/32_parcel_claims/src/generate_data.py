"""
Seeded generator for the synthetic claims, their CRM fields and the perception cache.

    python -m src.generate_data            # writes data/claims.parquet, data/perception_cache.parquet,
                                           # data/_truth.parquet

claims.parquet           what the support team has: email text, photo reference, CRM fields
perception_cache.parquet what the perception model read from each email + photo
_truth.parquet           the hidden segment of each claim; read only by the simulator and
                         the evaluation charts, never by a policy

All data is synthetic. The perception cache is simulated too: a noisy reading of the
hidden truth, in the same schema a live perception call returns (src/perception.py).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .world import SEGMENTS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
SEED = 32
N_CLAIMS = 5_000
N_IMAGES = 50
DAMAGE = ["none", "minor", "major", "lost"]

FIRST = ["Maya", "Leo", "Priya", "Tom", "Aisha", "Jonas", "Elena", "Sam", "Noor", "Diego",
         "Hana", "Felix", "Zoe", "Omar", "Ivy", "Marek", "Lina", "Ben", "Chloe", "Ravi"]
ITEMS = ["espresso machine", "desk lamp", "running shoes", "headphones", "ceramic vase",
         "backpack", "blender", "monitor stand", "board game", "winter jacket",
         "cookware set", "phone case", "office chair", "yoga mat", "smartwatch"]

OPEN = {
    "minor": ["The box for my {item} arrived with a dented corner and a small scratch on the {item}.",
              "My {item} came with a few scuffs. The packaging was a bit crushed."],
    "major": ["My {item} arrived crushed. The box was caved in and the {item} is broken.",
              "The {item} I ordered is cracked and does not work. The parcel was badly damaged."],
    "lost":  ["My {item} never arrived. Tracking says delivered, but there is nothing here.",
              "It has been two weeks and my {item} is still not here. The tracking stopped updating."],
    "none":  ["I received my {item} but I want to report a problem with the delivery.",
              "There is an issue with my {item} order."],
}
TONE = [  # by anger: calm, annoyed, angry
    ["Could you let me know the options? Thanks.", "Happy to send more photos if that helps."],
    ["This is the second time something like this has happened. Please sort it out.",
     "I expected better packaging for the price."],
    ["This is unacceptable. I want this fixed today or I am done ordering from you.",
     "I am furious. Nobody has answered my last message and I want a solution now."],
]
FRAUD_TELL = ["Please refund to a different card than the one I paid with.",
              "I need the full amount back immediately, no replacement.",
              "I already threw the box away, so I cannot send photos."]


def _u(rng, lo_hi, n):
    lo, hi = lo_hi
    return rng.uniform(lo, hi, n)


def generate(seed: int = SEED, n: int = N_CLAIMS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
        cols["ltv_12m_usd"][m] = _u(rng, p["ltv_12m"], k)
        cols["tenure_months"][m] = rng.integers(p["tenure"][0], p["tenure"][1] + 1, k)
        cols["order_value_usd"][m] = _u(rng, p["order"], k)
        cols["prior_claims"][m] = rng.integers(p["prior"][0], p["prior"][1] + 1, k)
        cols["true_anger"][m] = _u(rng, p["anger"], k)
        cols["true_fraud"][m] = _u(rng, p["fraud"], k)
        damage[m] = rng.choice(DAMAGE, size=k, p=p["damage"])

    claim_id = [f"CLM-{100000 + i}" for i in range(n)]
    emails = []
    for i in range(n):
        item = ITEMS[rng.integers(len(ITEMS))]
        tone = 0 if cols["true_anger"][i] < 0.4 else (1 if cols["true_anger"][i] < 0.75 else 2)
        parts = [rng.choice(OPEN[damage[i]]).format(item=item), rng.choice(TONE[tone])]
        if cols["true_fraud"][i] > 0.5:
            parts.append(rng.choice(FRAUD_TELL))
        emails.append(f"Hi, this is {FIRST[rng.integers(len(FIRST))]}. " + " ".join(parts))

    claims = pd.DataFrame({
        "claim_id": claim_id,
        "email_text": emails,
        "image_ref": [None if d == "lost" else f"images/parcel_{rng.integers(N_IMAGES):02d}.jpg" for d in damage],
        "ltv_12m_usd": cols["ltv_12m_usd"].round(2),
        "tenure_months": cols["tenure_months"].astype(int),
        "order_value_usd": cols["order_value_usd"].round(2),
        "prior_claims": cols["prior_claims"].astype(int),
    })

    # Perception: what a vision-language model reads from the email and photo. Noisy.
    seen = damage.copy()
    flip = rng.random(n) < 0.08
    for i in np.where(flip)[0]:
        if damage[i] in ("minor", "major"):
            seen[i] = "major" if damage[i] == "minor" else "minor"
    sev = np.select([seen == "none", seen == "minor", seen == "major", seen == "lost"],
                    [rng.uniform(0, .1, n), rng.uniform(.05, .45, n), rng.uniform(.45, .95, n), np.ones(n)])
    perception = pd.DataFrame({
        "claim_id": claim_id,
        "damage_type": seen,
        "severity": np.clip(sev + rng.normal(0, .04, n), 0, 1).round(3),
        "sentiment_anger": np.clip(cols["true_anger"] + rng.normal(0, .08, n), 0, 1).round(3),
        "fraud_signal": np.clip(cols["true_fraud"] + rng.normal(0, .08, n), 0, 1).round(3),
    })

    truth = pd.DataFrame({"claim_id": claim_id, "segment": [names[i] for i in seg], "true_damage": damage})
    return claims, perception, truth


def main() -> None:
    os.makedirs(DATA, exist_ok=True)
    claims, perception, truth = generate()
    claims.to_parquet(os.path.join(DATA, "claims.parquet"), index=False)
    perception.to_parquet(os.path.join(DATA, "perception_cache.parquet"), index=False)
    truth.to_parquet(os.path.join(DATA, "_truth.parquet"), index=False)
    print(f"wrote {len(claims):,} claims to {os.path.normpath(DATA)}")


if __name__ == "__main__":
    main()

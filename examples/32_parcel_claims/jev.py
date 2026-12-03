"""
jev.py: Jev (TypeSafe) reads each claim's email and photo. Code turns its answers into the
four numbers BanditDB sees.

Jev answers small questions, each with a calibrated probability:
    damage      which of: lost / none / minor / major
    severity    how bad, on five levels
    anger       how angry the customer sounds, on four levels
    three yes/no questions that point to a false claim

The readings for all 5,000 claims are saved in perception.csv, so the notebook runs without a
key. To read them again, or to read one claim live:

    pip install typesafe-sdk
    export TYPESAFE_API_KEY=...                 # https://console.typesafe.ai
    python jev.py                               # all 5,000 claims, a few minutes, well under $1
    python jev.py "My blender arrived crushed and I am furious." images/major_03.jpg
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PERCEPTION = os.path.join(HERE, "perception.csv")
IMAGES = {"TypeSafe-Danger-Zone-Images": "true"}      # required when a request includes a photo


# ─────────────────────────────────────────────────────────────────────────────
# The questions. All the wording Jev sees is here.
# ─────────────────────────────────────────────────────────────────────────────

def questions():
    from typesafe_sdk import Choice, Noul, NoulCriteria, Score

    return {
        "damage": Choice(
            instructions="What happened to the parcel, according to `email` and `photo`?",
            criteria={
                "lost": "The parcel never arrived.",
                "none": "The parcel arrived and the item is not damaged.",
                "minor": "The item arrived with small or cosmetic damage and still works.",
                "major": "The item arrived broken, crushed or unusable.",
            },
        ),
        "severity": Score(
            instructions="How bad is the problem for the customer in `email`?",
            criteria=[
                "Nothing is wrong with the item.",
                "The item has a cosmetic mark, scratch or dent.",
                "The item works, but a part is damaged or missing.",
                "The item is broken and cannot be used.",
                "The item is destroyed, or the parcel never arrived.",
            ],
        ),
        "anger": Score(
            instructions="How angry is the customer who wrote `email`?",
            criteria=[
                "The customer is calm and polite.",
                "The customer is mildly disappointed.",
                "The customer is clearly annoyed and wants action.",
                "The customer is furious, demanding or threatening.",
            ],
        ),
        "keep_and_refund": Noul(
            instructions="Does the customer in `email` ask for their money back while keeping the item?",
            criteria=NoulCriteria(true="They want a refund and say they will keep the item.",
                                  false="They want a fix, a replacement, or a refund and will send the item back."),
        ),
        "contradicts": Noul(
            instructions="Does `email` contradict itself about what happened to the parcel?",
            criteria=NoulCriteria(true="For example: it says nothing arrived, then describes the box.",
                                  false="The story is the same from start to end."),
        ),
        "cash_only": Noul(
            instructions="Does the customer in `email` refuse a replacement and insist on cash or a full payment?",
            criteria=NoulCriteria(true="They reject a replacement or coupon and want money only.",
                                  false="They ask for a replacement, or would accept one."),
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
# From Jev's answers to the four numbers. Decisions in code, where you can see them.
# ─────────────────────────────────────────────────────────────────────────────

def to_numbers(answers) -> dict:
    def level(score):                        # Score position 0..n-1  ->  0..1
        return score.score / (len(score.legend) - 1)

    damage = answers["damage"].choice
    # Fraud: any one of the three warning signs is enough ("noisy OR").
    clean = 1.0
    for q in ("keep_and_refund", "contradicts", "cash_only"):
        clean *= 1 - answers[q].noul
    return {
        "damage_type": damage,
        "severity": 1.0 if damage == "lost" else round(level(answers["severity"]), 3),
        "sentiment_anger": round(level(answers["anger"]), 3),
        "fraud_signal": round(1 - clean, 3),
    }


def read_claim(email_text: str, photo_path: str | None = None, client=None) -> dict:
    """Jev reads one claim. Returns damage_type, severity, sentiment_anger, fraud_signal."""
    from typesafe_sdk import Image, TypeSafeClient

    photo = Image(Path(os.path.join(HERE, photo_path))) if photo_path else "The customer sent no photo."
    own = client is None
    client = client or TypeSafeClient()
    try:
        response = client.system_one(state={"email": email_text, "photo": photo}, questions=questions(),
                                     extra_headers=IMAGES)
    finally:
        if own:
            client.close()
    return to_numbers(response.answers)


def read_all() -> None:
    """Reads every claim and saves perception.csv."""
    from typesafe_sdk import TypeSafeClient

    import world
    claims, _ = world.generate()
    with TypeSafeClient() as client, ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(lambda c: read_claim(c.email_text, c.image_ref, client),
                             claims.itertuples()))
    df = pd.DataFrame(rows)
    df.insert(0, "claim_id", claims["claim_id"].values)
    df.to_csv(PERCEPTION, index=False)
    print(f"wrote {len(df):,} readings to {os.path.basename(PERCEPTION)}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(read_claim(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
    else:
        read_all()

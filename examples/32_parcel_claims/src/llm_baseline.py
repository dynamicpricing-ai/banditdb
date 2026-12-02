"""
Build the LLM-only baseline cache: Gemini ranks the four actions for each claim, from the
same features BanditDB sees, the raw email, and the action costs. It is told the goal
(retained 12-month value minus cost) but, like any LLM, it never sees what happened after
earlier decisions. That is the gap the video is about.

    pip install google-genai
    GEMINI_API_KEY=... python -m src.llm_baseline      # first 4,000 claims -> data/llm_cache.csv

GEMINI_MODEL overrides the model (default below). The cache is committed, so viewers never
need a Gemini key to run the notebook.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from google import genai
from google.genai import types
import pandas as pd

from .generate_data import generate
from .world import ACTIONS, COUPON_FACE_SHARE, COUPON_REDEMPTION, REPLACEMENT_COST_SHARE, SPECIALIST_COST

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "data", "llm_cache.csv")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-carbon")   # Google's most capable stable model
N = 4_000            # the claims the notebook runs (src/experiment.py N_CLAIMS)

SYSTEM = f"""You resolve parcel claims for an online store. For each claim, rank the four
possible resolutions from best to worst for the business.

The goal: maximise the customer's expected spend over the next 12 months if they stay,
minus what the resolution costs. Costs to the store:
- refund: 100% of the order value
- replacement: about {REPLACEMENT_COST_SHARE:.0%} of the order value (goods + reshipping)
- store_coupon: a coupon worth {COUPON_FACE_SHARE:.0%} of the order value; about {COUPON_REDEMPTION:.0%} are redeemed
- support_specialist: ${SPECIALIST_COST:.0f} of a specialist's time; they talk to the customer and review the claim

Use only the information given. Answer with the ranking."""

SCHEMA = {
    "type": "object",
    "properties": {
        "ranking": {"type": "array", "items": {"type": "string", "enum": ACTIONS}},
    },
    "required": ["ranking"],
    "additionalProperties": False,
}


def describe(claim: pd.Series, perc: pd.Series) -> str:
    return (
        f"Email: {claim['email_text']}\n"
        f"Read from the email and photo: damage type {perc['damage_type']}, severity {perc['severity']:.2f} "
        f"(0-1), anger {perc['sentiment_anger']:.2f} (0-1), fraud signal {perc['fraud_signal']:.2f} (0-1)\n"
        f"CRM: expected 12-month spend ${claim['ltv_12m_usd']:,.0f}, customer for {claim['tenure_months']} months, "
        f"order value ${claim['order_value_usd']:,.2f}, {claim['prior_claims']} prior claims"
    )


def rank(client: genai.Client, text: str) -> str:
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        response_mime_type="application/json",
        response_json_schema=SCHEMA,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )
    for attempt in range(5):
        try:
            response = client.models.generate_content(model=MODEL, contents=text, config=config)
            body = json.loads(response.text)
            break
        except Exception:                      # rate limit, overload or a malformed answer: retry
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    ranking = [a for a in dict.fromkeys(body["ranking"]) if a in ACTIONS]
    ranking += [a for a in ACTIONS if a not in ranking]   # complete a partial ranking, keep its order
    return ",".join(ranking)


def main(n: int = N) -> None:
    claims, perception, _ = generate()
    perception = perception.set_index("claim_id")
    client = genai.Client()          # GEMINI_API_KEY or GOOGLE_API_KEY
    texts = [describe(claims.iloc[i], perception.loc[claims["claim_id"].iloc[i]]) for i in range(n)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rankings = list(pool.map(lambda t: rank(client, t), texts))
    pd.DataFrame({"claim_id": claims["claim_id"].iloc[:n], "ranking": rankings, "model": MODEL}).to_csv(CACHE, index=False)
    print(f"wrote {n:,} rankings from {MODEL} to {os.path.normpath(CACHE)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N)

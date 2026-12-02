"""
Perception: turning a claim email and photo into features.

    perceive(claim_id)                    -> the cached reading (every claim; no key needed)
    perceive_live(email_text, image_path) -> a live call to the perception model, same schema

Output schema (one dict per claim):
    damage_type      "none" | "minor" | "major" | "lost"
    severity         0..1
    sentiment_anger  0..1
    fraud_signal     0..1

The cache in this repo is simulated (a noisy reading of the synthetic truth, written by
src/generate_data.py). perceive_live() asks Google Gemini, which reads the email and the
photo and answers in this schema; it needs GEMINI_API_KEY (or GOOGLE_API_KEY) and
`pip install google-genai`. GEMINI_MODEL overrides the model.
"""
from __future__ import annotations

import json
import mimetypes
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "data", "perception_cache.parquet")
FIELDS = ["damage_type", "severity", "sentiment_anger", "fraud_signal"]
MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-carbon")

INSTRUCTIONS = """You read customer claims about parcels for an online store: the customer's
email and, if there is one, their photo of the parcel. Report:
- damage_type: "lost" if the parcel never arrived, otherwise "none", "minor" or "major"
- severity: how bad the damage or loss is, 0 (nothing wrong) to 1 (total loss)
- sentiment_anger: how angry the customer is, 0 (calm) to 1 (furious)
- fraud_signal: how likely the claim is false or exaggerated, 0 (no sign) to 1 (clearly false),
  e.g. the photo doesn't match the email, or the story is inconsistent
Judge only from the email and the photo."""

SCHEMA = {
    "type": "object",
    "properties": {
        "damage_type": {"type": "string", "enum": ["none", "minor", "major", "lost"]},
        "severity": {"type": "number", "minimum": 0, "maximum": 1},
        "sentiment_anger": {"type": "number", "minimum": 0, "maximum": 1},
        "fraud_signal": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": FIELDS,
    "additionalProperties": False,
}

_cache: pd.DataFrame | None = None


def load_cache() -> pd.DataFrame:
    global _cache
    if _cache is None:
        _cache = pd.read_parquet(CACHE).set_index("claim_id")
    return _cache


def perceive(claim_id: str) -> dict:
    row = load_cache().loc[claim_id]
    return {"claim_id": claim_id, **{f: (row[f] if f == "damage_type" else float(row[f])) for f in FIELDS}}


def perceive_live(email_text: str, image_path: str | None = None) -> dict:
    """One live call to Gemini, for the video. Same schema as perceive()."""
    from google import genai
    from google.genai import types

    parts = [types.Part.from_text(text=f"Email:\n{email_text}")]
    if image_path:
        with open(image_path, "rb") as f:
            mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
            parts.append(types.Part.from_bytes(data=f.read(), mime_type=mime))
    response = genai.Client().models.generate_content(
        model=MODEL,
        contents=[types.Content(role="user", parts=parts)],
        config=types.GenerateContentConfig(
            system_instruction=INSTRUCTIONS,
            response_mime_type="application/json",
            response_json_schema=SCHEMA,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        ),
    )
    body = json.loads(response.text)
    out = {"damage_type": body["damage_type"]}
    out.update({f: min(max(float(body[f]), 0.0), 1.0) for f in FIELDS[1:]})
    return out

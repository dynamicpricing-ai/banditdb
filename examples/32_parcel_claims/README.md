# 32 · Parcel claims automation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dynamicpricing-ai/banditdb/blob/main/examples/32_parcel_claims/notebook/parcel_claims.ipynb)

A support team resolves parcel claims four ways: **refund, replacement, store coupon or
support specialist**. The best one depends on the customer. BanditDB learns which works
for whom from the outcomes, stays inside a refund budget, and adapts when the world
changes. It is compared with a random policy, a fixed rule, an LLM that ranks the actions,
and an oracle that knows the hidden truth.

All data is synthetic: customers, emails and outcomes.

## Quickstart (5 minutes)

```bash
git clone https://github.com/dynamicpricing-ai/banditdb
cd banditdb/examples/32_parcel_claims
pip install -r requirements.txt

docker run -d -p 8080:8080 simeonlukov/banditdb:latest     # local BanditDB
# or BanditDB cloud: free account at banditdb.com, then
# export BANDITDB_URL=... BANDITDB_API_KEY=...

jupyter notebook notebook/parcel_claims.ipynb
```

The whole notebook runs in about 30 seconds against a local server. The only key it can
use is a BanditDB cloud key; perception and LLM answers are cached.

In **Colab**, the first cell clones this repo and reads `BANDITDB_URL` and
`BANDITDB_API_KEY` from Colab's Secrets panel (Colab cannot run Docker).

⭐ If this helped, [star BanditDB](https://github.com/dynamicpricing-ai/banditdb).

## What the notebook shows

| Section | What it shows |
|---|---|
| 0–4 | The problem, the data, perception output, the actions and the reward |
| 5 | A BanditDB campaign: 4 arms, 13 named features, Thompson Sampling, a refund budget |
| 6–7 | The baselines, then 4,000 claims streamed through every policy |
| 8 | Cumulative net value (chart 1), $ per 1,000 claims, action mix (2), choices per segment (3) |
| 9 | Refunds against the budget (4) |
| 10 | Why it chose that: per-segment value of each action, from the log alone (5) |
| 11 | Drift: replacements slow down at claim 2,500 (6) |
| 12 | The production version in about ten lines |

**Reward:** `1[retained] × LTV_12m − cost(action)`, in dollars, scaled to 0–1 for BanditDB.

## Results (local server, typical run)

| Policy | Share of oracle | Last 500 claims | Net value per 1,000 claims |
|---|---|---|---|
| Oracle | 100% | 100% | $581k |
| **BanditDB** | **82–85%** | **84–88%** | **$480–495k** |
| Fixed rule | 77% | 61% | $447k |
| Random | 60% | 65% | $348k |

- **BanditDB starts below the fixed rule** while it explores (about 70% of the oracle in
  the first 500 claims), passes it around claim 1,000–1,500, and reaches about 90% before
  the drift.
- **After the drift** (claim 2,500) the fixed rule keeps sending replacements and falls to
  61%; BanditDB shifts away from them and recovers to 84–88%.
- **Refunds:** BanditDB ends at about 452 of its 480-refund budget. The fixed rule spends
  its budget first come, first served, and runs out at claim 3,259.
- **Numbers vary between runs** by a few points: BanditDB's Thompson Sampling draws are not
  seeded, and the simulator's outcomes are. The baselines are identical in every run.
- **LLM-only** is not in this table yet; see open items.

## Files

| File | What it does |
|---|---|
| `notebook/parcel_claims.ipynb` | The video, section by section, with outputs. Rebuild with `build_notebook.py`. |
| `src/world.py` | The hidden world: segments, retention per action, costs, drift, budget |
| `src/generate_data.py` | Seeded generator: 5,000 claims, CRM fields, perception cache, hidden truth |
| `src/simulator.py` | Returns the outcome of an action, with the same random draws for every policy |
| `src/features.py` | The context: 4 perception + 4 CRM features + 5 "value at stake" features |
| `src/perception.py` | Cached perception reader, and `perceive_live()`: one Gemini call on the email + photo |
| `src/policies.py` | Random, fixed rule, LLM-only (cached) and oracle |
| `src/banditdb_policy.py` | `connect()`, the campaign, and `predict` / `reward` |
| `src/loop.py`, `src/experiment.py` | The decision loop and one full run |
| `src/explain.py` | Doubly-robust per-segment value of each action, from the log alone |
| `src/plots.py` | Charts 1–6 |
| `src/llm_baseline.py` | Builds `data/llm_cache.csv` with Gemini (needs a Gemini key, once) |
| `tests/test_simulator.py` | The simulator's design margins; BanditDB end to end if `BANDITDB_URL` is set |

## How it is built, and why

- **No rigged baselines.** Every policy sees the same context and is held to the same
  refund budget. The fixed rule is a sensible day-one rule (refund if lost, specialist if
  angry, otherwise replacement), not a straw man; before the drift it reaches 80–89% of the
  oracle.
- **Thompson Sampling, not LinUCB.** TS randomises every choice, so the decision log
  supports causal estimates (section 10); LinUCB's choices are deterministic. In testing,
  LinUCB also got stuck on wrong answers for whole segments.
- **Value-at-stake features** (LTV × lost, severity, anger, fraud, tenure). Net value is
  roughly retention × LTV. Without these features a per-arm linear model cannot tell apart
  two high-LTV segments that need opposite actions. Fit on 20,000 random claims, the linear
  model's ceiling is 92% of the oracle without them and 94.6% with them.
- **4,000 claims, drift at 2,500.** With noisy outcomes, BanditDB needs about 1,500 claims
  to converge; at 2,000 claims with drift at 1,200 it had not converged before the world
  changed.
- **The refund budget is BanditDB's own pacing** (`PacingConfig`). It covers the whole run
  (480 refunds over 4,000 claims) because budgets don't reset; a weekly cap would need
  one campaign per week.

## Open items

- **Perception.** The cache is simulated (a noisy reading of the hidden truth), so the
  notebook needs no key. `perceive_live()` calls Gemini on the email and photo, and
  section 3 runs it on one claim when `GEMINI_API_KEY` is set. It has not been run
  against the real API yet.
- **LLM-only baseline.** Run `pip install google-genai && GEMINI_API_KEY=... python -m src.llm_baseline` once
  (4,000 calls to `gemini-4-carbon` at low thinking; `GEMINI_MODEL` overrides), commit `data/llm_cache.csv`, then
  rebuild the notebook.
  The world must not be retuned after seeing the LLM's answers.
- **Parcel photos.** `data/images/` is empty; the notebook doesn't display photos yet.
- **Cloud free tier.** One notebook run makes 4,000 `predict` and 4,000 `reward` calls.
  Check that the free tier covers several runs, and time a run against cloud.

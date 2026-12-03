# 32 · Parcel claims: let BanditDB learn the best fix for each customer

An online store gets parcel claims ("my blender arrived crushed"). Support can fix each one
four ways: **refund, replacement, store coupon, or a call with a support specialist**. The
best fix depends on the customer. BanditDB learns which fix works for whom from what
happened next, keeps refunds inside a budget, and adapts when things change.

```
email + photo ──► Jev reads it ──► 13 numbers ──► BanditDB picks a fix ──► did the customer stay?
                                                        ▲                          │
                                                        └──────── reward ◄─────────┘
```

All data is made up: customers, emails, parcel photos and outcomes.

## Run it (about 5 minutes)

```bash
git clone https://github.com/dynamicpricing-ai/banditdb
cd banditdb/examples/32_parcel_claims
pip install -r requirements.txt notebook
```

Then pick where BanditDB runs:

- **On your computer:** install [Docker Desktop](https://www.docker.com/products/docker-desktop/),
  start it, and run `docker run -d -p 8080:8080 simeonlukov/banditdb:latest`
- **BanditDB cloud:** create a free account at [banditdb.com](https://banditdb.com), then
  `export BANDITDB_URL=... BANDITDB_API_KEY=...` with your URL and API key

Open the notebook with `jupyter notebook parcel_claims.ipynb` and choose **Run → Run All Cells**.
It takes about 30 seconds on a local server.

No other keys are needed. A TypeSafe key is optional (see `jev.py`).

⭐ If this helped, [star BanditDB](https://github.com/dynamicpricing-ai/banditdb).

## What's in the folder

| File | What it is |
|---|---|
| `parcel_claims.ipynb` | **Start here.** The whole story, section by section, with charts. |
| `world.py` | The fake store: customers, claims, and what happens after each fix. |
| `policies.py` | Who decides: BanditDB and the four it's compared with, and the loop that runs them. |
| `charts.py` | The six charts. |
| `emails.jsonl` | 384 email templates (12 per mix of damage, tone and fraud). `world.py` fills in name, item and order number. |
| `images/` | 30 parcel photos (intact, minor damage, major damage), drawn in code. |
| `perception.csv` | What Jev read from each claim's email and photo: four numbers per claim. |
| `jev.py` | How those readings were made: the questions Jev answers, and the code that turns its answers into numbers. Optional to run. |
| `dev/` | For maintainers: tests, the photo generator, the email template checker, and the script that rebuilds the notebook. |

## What you'll see

| | Share of the best possible | Last 500 claims |
|---|---|---|
| Oracle (knows the hidden rules) | 100% | 100% |
| **BanditDB** | **83–85%** | **81–88%** |
| Fixed rule | 77% | 60% |
| Random | 59% | 65% |

- **BanditDB starts out exploring** (75–80% of the best possible in the first 500 claims),
  then catches up with the fixed rule. Between claims 1,500 and 2,500 it gets 88–91%, the
  fixed rule 88%. The fixed rule is a good rule while the world stays the same.
- **At claim 2,500, replacements slow down.** The fixed rule keeps sending them and drops
  to 57%. BanditDB moves away from them and stays at 80–84%. Its running total passes the
  fixed rule around claim 2,600–2,950.
- **Refunds:** BanditDB ends at 445–477 of its 480-refund budget. The fixed rule refunds
  every "lost" claim, including fraudulent ones, and runs out around claim 2,700.
- **That's $30–41k more** net value per 1,000 claims than the fixed rule.
- Numbers move by a point or two per run, because BanditDB's choices are random by
  design. The other policies give the same numbers every time.

## How it's built, and why

- **Fair comparison.** Every policy sees the same numbers for each claim, gets the same
  dice rolls for outcomes, and has the same refund budget. The fixed rule is a sensible
  day-one rule, not a straw man: before the change it gets 87% of the best possible.
- **Jev reads, code decides what the reading means, BanditDB picks the fix.** Jev answers
  small questions with probabilities (see `jev.py`); it never chooses the action.
- **Exploration (`ALPHA = 0.3`).** At 0.2 the average was a point higher, but about one run
  in ten got stuck and only tied the fixed rule. At 0.3 every one of 16 runs finished ahead.
- **Reward:** `1[customer stayed] × their 12-month spend − cost of the fix`, in dollars,
  scaled to 0–1 for BanditDB.
- **Thompson Sampling.** It randomises its choices a little, which keeps it learning and
  makes the "why it chose that" analysis (section 10) possible.
- **"Value at stake" features** (customer value × each signal). Without them, BanditDB can't
  tell apart two valuable customer types that need opposite fixes.
- **The refund budget is BanditDB's own** (`PacingConfig`), over the whole run of 4,000
  claims.

## Still open

- **BanditDB cloud:** one run makes 4,000 predictions and 4,000 rewards. Check the free tier
  covers a few runs, and time a run against cloud.

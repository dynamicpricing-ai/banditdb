"""Build notebook/parcel_claims.ipynb, run it, and save it with outputs.

    BANDITDB_URL=http://localhost:8080 .venv/bin/python build_notebook.py

The notebook's section order is the video's order. Edit the cells here, not in the .ipynb.
"""
import os

import nbformat as nbf
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "notebook", "parcel_claims.ipynb")
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Parcel claims automation with BanditDB

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dynamicpricing-ai/banditdb/blob/main/examples/32_parcel_claims/notebook/parcel_claims.ipynb)
⭐ If this is useful, [star BanditDB on GitHub](https://github.com/dynamicpricing-ai/banditdb).

## 0 · The problem

Businesses make the same small decision thousands of times. A situation comes in, there
are a few possible responses, each costs something different, and the best one depends on
who it's for: which offer to show, which price to quote, how to resolve a complaint.

- **Hand-written rules** don't adapt when things change.
- **A/B tests** pick one winner for everyone.
- **An LLM** can read the situation, but it doesn't know your economics and doesn't learn
  from what happened next.

What's needed is something that picks an action for each situation, sees the outcome, gets
better over time and stays within a budget. That's a **contextual bandit**, and
**BanditDB** is a database built for it.

**This project:** a support team gets hundreds of parcel claims a day and has four ways to
resolve each one: **refund, replacement, store coupon or support specialist**.

> All data in this notebook is synthetic: customers, emails, photos and outcomes."""),

    md("## 1 · Setup"),
    code("""import os, sys
if "google.colab" in sys.modules:              # Colab: fetch the repo, then use BanditDB cloud
    !git clone -q --depth 1 https://github.com/dynamicpricing-ai/banditdb /content/banditdb
    %cd /content/banditdb/examples/32_parcel_claims/notebook
    !pip install -q -r ../requirements.txt
    from google.colab import userdata          # add both in Colab's "Secrets" panel (free key: banditdb.com)
    os.environ["BANDITDB_URL"] = userdata.get("BANDITDB_URL")
    os.environ["BANDITDB_API_KEY"] = userdata.get("BANDITDB_API_KEY")
sys.path.insert(0, os.path.abspath(".."))      # the repo's src/ package

import pandas as pd
from IPython.display import display
pd.set_option("display.width", 160, "display.max_colwidth", 120)

from src.banditdb_policy import connect
db = connect()          # BANDITDB_URL + BANDITDB_API_KEY for BanditDB cloud, else a local server
print(db.server_info())"""),

    md("## 2 · The data\n\n5,000 synthetic claims: the email, a photo, and four fields from the CRM."),
    code("""from src.experiment import load_data
data = load_data()
data.claims.head(3)"""),
    code("""data.claims[["ltv_12m_usd", "tenure_months", "order_value_usd", "prior_claims"]].describe().round(0)"""),

    md("""## 3 · Perception: turning an email into features

A vision-language model (Google Gemini) reads the email and the photo and returns four
numbers. Here is one claim. Perception outputs are cached, so the notebook needs no model key."""),
    code("""from src.perception import perceive
claim = data.claims.iloc[0]
print(claim["email_text"], "\\n")
perceive(claim["claim_id"])"""),
    code("""# With a Gemini key, the same reading live (one call):
if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
    from src.perception import perceive_live
    print(perceive_live(claim["email_text"]))
else:
    print("set GEMINI_API_KEY to call Gemini live; the cached reading above is what the run uses")"""),
    code("""from src.features import FEATURES
print(f"context: {len(FEATURES)} features + a constant 1 = {len(FEATURES) + 1} dimensions\\n")
data.contexts.head(3).round(2)"""),

    md("""The last five features are the **value at stake**: LTV times each signal. They let a
linear model learn that anger or damage matters more for a customer who is worth more."""),

    md("## 4 · Actions and reward"),
    code("""from src.world import ACTIONS, reward_formula, REPLACEMENT_COST_SHARE, COUPON_FACE_SHARE, COUPON_REDEMPTION, SPECIALIST_COST
pd.DataFrame({"action": ACTIONS, "cost to the merchant": [
    "100% of the order value",
    f"{REPLACEMENT_COST_SHARE:.0%} of the order value (goods + reshipping)",
    f"{COUPON_FACE_SHARE:.0%} of the order value, {COUPON_REDEMPTION:.0%} redeemed",
    f"${SPECIALIST_COST:.0f} flat (handling time)"]})"""),
    code("""print(reward_formula())"""),

    md("""## 5 · Create the BanditDB campaign

- **Algorithm: Thompson Sampling.** It randomises each choice in proportion to how likely
  each action is to be best. That explores without wasting much, and it makes the log
  usable for causal analysis later (section 10).
- **Four arms**, the **named context**, and a **refund budget**: refunds for at most 12% of
  claims. BanditDB enforces the budget itself, pricing refunds higher as the budget tightens."""),
    code("""from src import experiment as ex
from src.banditdb_policy import create_campaign
create_campaign(db, ex.CAMPAIGN_ID, refund_cap=ex.REFUND_CAP, horizon=ex.N_CLAIMS,
                algorithm=ex.ALGORITHM, alpha=ex.ALPHA)
db.pacing(ex.CAMPAIGN_ID)["resources"]"""),

    md("""## 6 · Baselines

Every baseline sees the same context and is held to the same refund budget.

- **Random**: picks uniformly.
- **Fixed rule**: refund if lost, specialist if angry, otherwise replacement.
- **LLM-only**: Gemini ranks the four actions from the same features and the email
  (answers cached in `data/llm_cache.csv`). It is told the goal and the costs, but never
  sees what happened after earlier decisions.
- **Oracle**: the ceiling. It knows the hidden truth."""),
    code("""from src.policies import FixedRule
x = data.contexts.iloc[0].to_dict()
FixedRule().choose(0, x, ACTIONS)"""),

    md("""## 7 · The loop

For each of 4,000 claims: `predict` (get BanditDB's intuition) → resolve the claim → the
simulator returns the outcome → `reward` (record it). Every policy runs on the same claim
stream with the same random draws."""),
    code("""arm, interaction_id = db.predict(ex.CAMPAIGN_ID, data.contexts.iloc[0].to_dict())
print(arm, interaction_id)"""),
    code("""results = ex.run(data, db)        # recreates the campaign, then runs every policy"""),

    md("## 8 · Results"),
    code("""from src import plots
summary = ex.summary(results)
summary.style.format({"net value": "${:,.0f}", "share of oracle": "{:.1%}",
                      "share of oracle, last 500": "{:.1%}", "per 1,000 claims": "${:,.0f}"})"""),
    code("""plots.cumulative_reward(results);"""),
    code("""saved = summary.loc["BanditDB", "per 1,000 claims"] - summary.loc["Fixed rule", "per 1,000 claims"]
print(f"BanditDB vs. the fixed rule: ${saved:,.0f} more net value per 1,000 claims")"""),
    code("""plots.action_mix(results["BanditDB"]);"""),
    code("""from src.world import DRIFT_AT
plots.segment_heatmap(results["BanditDB"], data.truth["segment"].to_numpy(), DRIFT_AT - 1_000, DRIFT_AT);"""),

    md("""## 9 · Budget

BanditDB learns a price for each refund and raises it when spending runs ahead of the
budget, so refunds go to the claims where they are worth the most. The fixed rule spends
refunds first come, first served."""),
    code("""plots.refund_budget(results, ex.REFUND_CAP);"""),
    code("""db.pacing(ex.CAMPAIGN_ID)["resources"]"""),

    md("""## 10 · Why it chose that

The estimate below uses only the decision log (context, action, reward), not the hidden
truth. For each segment a support lead could define, it shows the estimated net value per
claim of each action, with 95% intervals; the fixed rule's choice is hatched. Thompson
Sampling's randomised choices are what make this estimate possible. Where BanditDB rarely
tried an action, the log can't say much about it, and the chart says so."""),
    code("""from src.explain import segment_effects
effects = segment_effects(results["BanditDB"].iloc[:DRIFT_AT], data.contexts)
plots.cate_bars(effects);"""),
    code("""effects.pivot(index="segment", columns="action", values="value_usd").round(0)"""),

    md("""## 11 · Drift

At claim 2,500 a carrier stock-out makes replacements slow, and the retention a
replacement buys halves. Nobody tells the policies."""),
    code("""plots.drift_window(results);"""),

    md("""## 12 · Putting it in production

About ten lines: the claim webhook asks BanditDB for an action, and the ticket-closed event
records the outcome.

```python
from banditdb import Client
db = Client(os.environ["BANDITDB_URL"], api_key=os.environ["BANDITDB_API_KEY"])

@app.post("/claims")                      # new claim arrives
def on_claim(claim):
    context = build_context(claim, perceive(claim))
    action, interaction_id = db.predict("parcel_claims", context)
    tickets.create(claim, action, interaction_id=interaction_id)

@app.post("/tickets/closed")              # weeks later: did the customer stay?
def on_ticket_closed(ticket):
    db.reward(ticket.interaction_id, scaled_reward(ticket))
```

**Try it on your own decisions:** create a free BanditDB cloud account at
[banditdb.com](https://banditdb.com/?utm_source=youtube&utm_medium=video&utm_campaign=neuralnine_parcel_claims),
or run it locally with `docker run -p 8080:8080 simeonlukov/banditdb:latest`.

**BanditDB by [DynamicPricing.AI](https://dynamicpricing.ai)** ·
⭐ [Star it on GitHub](https://github.com/dynamicpricing-ai/banditdb)"""),
]

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(OUT)}}).execute()
nbf.write(nb, OUT)
print(f"wrote {os.path.relpath(OUT, HERE)}")

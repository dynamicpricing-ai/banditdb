"""For maintainers: build parcel_claims.ipynb, run it, and save it with its outputs.

    pip install nbformat nbclient ipykernel pytest
    BANDITDB_URL=http://localhost:8080 python dev/build_notebook.py

The notebook's sections are the video's order. Edit the cells here, not in the .ipynb.
"""
import os

import nbformat as nbf
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "parcel_claims.ipynb")
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Parcel claims automation with BanditDB

⭐ If this is useful, [star BanditDB on GitHub](https://github.com/dynamicpricing-ai/banditdb).

**In one minute.** An online store gets parcel claims ("my blender arrived crushed"). Each
one can be fixed four ways: refund, replacement, store coupon or a call with a support
specialist. The best fix depends on the customer.

```
email + photo ──► Jev reads it ──► 13 numbers ──► BanditDB picks a fix ──► did the customer stay?
                                                        ▲                          │
                                                        └──────── reward ◄─────────┘
```

Over 4,000 claims, BanditDB gets **83–85%** of the best possible result. A sensible fixed
rule gets **77%**. The difference is about **$30–40k per 1,000 claims**, and most of it comes
after claim 2,500, when the world changes and the rule keeps doing what used to work. The
results table is in section 8.

## 0 · The problem

Businesses make the same small decision thousands of times. A situation comes in, there
are a few possible responses, each costs something different, and the best one depends on
who it's for: which offer to show, which price to quote, how to resolve a complaint.

- **Hand-written rules** don't adapt when things change.
- **A/B tests** pick one winner for everyone.
- **An LLM** can read the situation, but it doesn't know your economics and doesn't learn
  from what happened next.

What's needed is something that picks an action for each situation, sees the outcome, gets
better over time and stays within a budget. That's a **contextual bandit**: it tries actions,
sees what happened, and shifts toward what works, separately for each kind of situation.
**BanditDB** is a database built for it: you ask it for an action, and later tell it how it
went.

**This project:** a support team gets hundreds of parcel claims a day and has four ways to
resolve each one: **refund, replacement, store coupon or support specialist**.

> All data in this notebook is synthetic: customers, emails, photos and outcomes."""),

    md("""## 1 · Setup

Needs a BanditDB server, either one:

- **Local:** start Docker, then run `docker run -d -p 8080:8080 simeonlukov/banditdb:latest`
- **Cloud:** set `BANDITDB_URL` and `BANDITDB_API_KEY` from your free
  [BanditDB cloud](https://banditdb.com) account before starting Jupyter"""),
    code("""import os
import pandas as pd
pd.set_option("display.width", 160, "display.max_colwidth", 120)

import world, policies, charts                 # the three files next to this notebook
db = policies.connect()
print(db.server_info())"""),

    md("## 2 · The data\n\n5,000 synthetic claims: the email, a photo of the parcel, and four fields from the CRM."),
    code("""data = world.load()
data.claims.head(3)"""),
    code("""data.claims[["ltv_12m_usd", "tenure_months", "order_value_usd", "prior_claims"]].describe().round(0)"""),

    md("""## 3 · Perception: turning an email into numbers

**Jev**, a System One model from [TypeSafe](https://typesafe.ai), reads the email and the photo.
It answers six small questions, each with a probability: what happened to the parcel, how bad
it is, how angry the customer is, and three warning signs of a false claim. Code in `jev.py`
turns the answers into four numbers. Jev's readings for all 5,000 claims are saved in
`perception.csv`, so the notebook needs no TypeSafe key. Here is one claim."""),
    code("""from IPython.display import Image, display
claim = data.claims.iloc[0]
print(claim["email_text"])
display(Image(claim["image_ref"], width=420))
data.perception.iloc[0]"""),
    code("""# With a TypeSafe key, the same reading, live:
if os.environ.get("TYPESAFE_API_KEY"):
    import jev
    print(jev.read_claim(claim["email_text"], claim["image_ref"]))
else:
    print("Set TYPESAFE_API_KEY to try it live. The run below uses the saved readings.")"""),
    code("""# How well did Jev read? Only possible here, because the data is made up.
seen = data.perception.merge(data.truth, on="claim_id")
print(f"damage type right: {(seen.damage_type == seen.true_damage).mean():.1%}")
print(f"anger, correlation with the truth: {seen.sentiment_anger.corr(seen.true_anger):.2f}")
fraud = seen.true_fraud > 0.5
print(f"fraud signal: {seen.fraud_signal[fraud].mean():.2f} on false claims, "
      f"{seen.fraud_signal[~fraud].mean():.2f} on honest ones")"""),
    md("""BanditDB sees each claim as a list of numbers between 0 and 1, called the **context**:
the four that Jev read, four from the CRM, and five combinations of them. A constant 1 is
added so BanditDB can also learn how well each fix does on average."""),
    code("""print(f"context: {len(world.FEATURES)} numbers per claim, plus a constant 1\\n")
data.contexts.head(3).round(2)"""),
    md("""The last five numbers are the **value at stake**: customer value times each signal. They let
BanditDB learn that anger or damage matters more for a customer who is worth more."""),

    md("## 4 · Actions and reward"),
    code("""pd.DataFrame({"action": world.ACTIONS, "cost to the store": [
    "100% of the order value",
    f"{world.REPLACEMENT_COST_SHARE:.0%} of the order value (goods + reshipping)",
    f"{world.COUPON_FACE_SHARE:.0%} of the order value, {world.COUPON_REDEMPTION:.0%} redeemed",
    f"${world.SPECIALIST_COST:.0f} of a specialist's time"]})"""),
    md("""The **reward** is what BanditDB tries to get more of: if the customer stays, their
expected spend over the next year, minus what the fix cost. BanditDB wants a number between
0 and 1, so the dollars are scaled to that range."""),
    code("""print(world.reward_formula())"""),

    md("""## 5 · Create the BanditDB campaign

- **Algorithm: Thompson Sampling.** It picks each action about as often as it believes that
  action is the best one. Early on, when it's unsure, it tries everything; as it learns, it
  settles on the winners but keeps checking a little. That randomness also makes the
  "why it chose that" analysis in section 10 possible.
- **Four actions**, the **named context**, and a **refund budget**: refunds for at most 12% of
  claims. BanditDB enforces the budget itself, making refunds pricier as the budget tightens."""),
    code("""policies.create_campaign(db)
db.pacing(policies.CAMPAIGN_ID)["resources"]"""),

    md("""## 6 · Baselines

Every baseline sees the same context and is held to the same refund budget.

- **Random**: picks any action.
- **Fixed rule**: refund if lost, specialist if angry, otherwise replacement.
- **Oracle**: the ceiling. It knows the hidden rules of the world, which no real policy
  could. "Share of the best possible" in the results means share of what the oracle got."""),
    code("""x = data.contexts.iloc[0].to_dict()
policies.FixedRule().choose(0, x, world.ACTIONS)"""),

    md("""## 7 · The loop

For each of 4,000 claims: `predict` (ask BanditDB) → resolve the claim → the simulator says
what happened → `reward` (tell BanditDB). Every policy gets the same claims and the same
dice rolls."""),
    code("""action, interaction_id = db.predict(policies.CAMPAIGN_ID, data.contexts.iloc[0].to_dict())
print(action, interaction_id)"""),
    code("""results = policies.run(data, db)        # starts a fresh campaign, then runs every policy"""),

    md("## 8 · Results"),
    code("""summary = policies.summary(results)
summary.style.format({"net value": "${:,.0f}", "share of oracle": "{:.1%}",
                      "share of oracle, last 500": "{:.1%}", "per 1,000 claims": "${:,.0f}"})"""),
    code("""charts.cumulative_reward(results);"""),
    code("""gain = summary.loc["BanditDB", "per 1,000 claims"] - summary.loc["Fixed rule", "per 1,000 claims"]
print(f"BanditDB vs. the fixed rule: ${gain:,.0f} more net value per 1,000 claims")"""),
    code("""charts.action_mix(results["BanditDB"]);"""),
    code("""charts.segment_heatmap(results["BanditDB"], data.truth["segment"].to_numpy(), world.DRIFT_AT - 1_000, world.DRIFT_AT);"""),

    md("""## 9 · Budget

BanditDB puts a price on each refund and raises it when spending runs ahead of the budget,
so refunds go where they are worth the most. The fixed rule spends refunds first come,
first served."""),
    code("""charts.refund_budget(results, policies.REFUND_CAP);"""),
    code("""db.pacing(policies.CAMPAIGN_ID)["resources"]"""),

    md("""## 10 · Why it chose that

This uses only BanditDB's decision log (context, action, reward), not the hidden rules. For
each kind of claim a support lead could define, it estimates what each action is worth per
claim, with a range it is 95% sure of; the fixed rule's choice is hatched. Where BanditDB rarely tried
an action, the log can't say much, and the chart says so."""),
    code("""values = charts.segment_values(results["BanditDB"].iloc[:world.DRIFT_AT], data.contexts)
charts.why_it_chose(values);"""),
    code("""values.pivot(index="segment", columns="action", values="value_usd").round(0)"""),

    md("""## 11 · Drift: the world changes

At claim 2,500 a carrier stock-out makes replacements slow, and the chance a replacement
keeps the customer halves. Nobody tells the policies."""),
    code("""charts.drift_window(results);"""),

    md("""## 12 · Putting it in production

About ten lines: the claim webhook asks BanditDB for an action, and the ticket-closed event
records the outcome.

```python
from banditdb import Client
db = Client(os.environ["BANDITDB_URL"], api_key=os.environ["BANDITDB_API_KEY"])

@app.post("/claims")                      # new claim arrives
def on_claim(claim):
    context = build_context(claim, jev.read_claim(claim.email, claim.photo))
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
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": HERE}}).execute()
nbf.write(nb, OUT)
print(f"wrote {os.path.relpath(OUT, HERE)}")

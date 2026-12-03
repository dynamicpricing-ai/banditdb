"""Check a batch of email templates: python3 check_emails.py file.jsonl"""
import collections, difflib, json, re, sys

rows = []
for n, line in enumerate(open(sys.argv[1]), 1):
    if line.strip():
        try:
            rows.append(json.loads(line))
        except Exception as e:
            print(f"line {n}: not valid JSON ({e})")
print("templates:", len(rows))
print("per group:", dict(collections.Counter((r["damage"], r["tone"], r["fraud"]) for r in rows)))
for i, r in enumerate(rows, 1):
    t = r["text"]
    extra = set(re.findall(r"\{(\w+)\}", t)) - {"name", "item", "order_id"}
    broken = re.findall(r"\{[^}]*$|\{\w+(?=[^}\w])", t)
    if extra or broken or t.count("{") != t.count("}"):
        print(f"#{i} placeholder problem: {t[:90]!r}")
    if "{item}" not in t:
        print(f"#{i} no {{item}}: {t[:90]!r}")
L = [len(r["text"]) for r in rows]
print("length: under 80:", sum(l < 80 for l in L), " 80-450:", sum(80 <= l <= 450 for l in L), " over 450:", sum(l > 450 for l in L))
first = collections.Counter(re.split(r"[\s,:;.!]+", r["text"])[0] for r in rows)
print("most common first words:", first.most_common(6))
print("bullet lists:", sum("\n-" in r["text"] or "\n•" in r["text"] for r in rows),
      " P.S. at start:", sum(r["text"].startswith("P.S.") for r in rows))
sims = sorted(((difflib.SequenceMatcher(None, a["text"], b["text"]).ratio(), i + 1, j + 1)
               for i, a in enumerate(rows) for j, b in enumerate(rows) if i < j), reverse=True)
print("most similar pairs:", [(round(s, 2), i, j) for s, i, j in sims[:4]])

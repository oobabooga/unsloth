"""Rows for the SFL study: FineTome-100k single-turn chat (train 3 x 640 rows, disjoint per seed; 192 held-out rows to pick rates, 192 other rows to report),
wikitext-2 test as unrelated general text."""
import hashlib, json, lzma, os, random
from datasets import load_dataset
d = load_dataset("mlabonne/FineTome-100k", split="train")
idx = list(range(len(d))); random.Random(0).shuffle(idx)
rows, seen = [], set()
for i in idx:
    c = d[i]["conversations"]
    if len(c) != 2 or c[0]["from"] != "human" or c[1]["from"] != "gpt": continue
    q, a = c[0]["value"].strip(), c[1]["value"].strip()
    if not (200 <= len(q) + len(a) <= 1700) or len(a) < 40 or q in seen: continue
    seen.add(q); rows.append([q, a])
    if len(rows) == 1920 + 384: break
assert len(rows) == 2304, len(rows)
w = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
general = "".join(w["text"])[:200_000]
json.dump(dict(tune=rows[:192], report=rows[192:384], train=rows[384:], general=general), lzma.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "finetome.json.xz"), "wt"))
print("DATA_SHA", hashlib.sha256(json.dumps([rows, general]).encode()).hexdigest()[:16], len(rows), sum(len(q) + len(a) for q, a in rows) / len(rows))

#!/usr/bin/env python3
"""Write states.json with the state order reversed (second differential pass: head first, then base)."""
import json
import sys

d = json.load(open(sys.argv[1], encoding = "utf-8"))
d["paths"] = dict(reversed(list(d["paths"].items())))
json.dump(d, open(sys.argv[2], "w", encoding = "utf-8"), indent = 2)
print("reversed:", list(d["paths"]))

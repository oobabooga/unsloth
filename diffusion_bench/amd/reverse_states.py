#!/usr/bin/env python3
"""states.json with the state order reversed (head first, then base): the second differential pass of an ABBA run."""
import json
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = json.loads(src.read_text(encoding = "utf-8"))
d["paths"] = dict(reversed(list(d["paths"].items())))
dst.write_text(json.dumps(d, indent = 2), encoding = "utf-8")
print("state order:", list(d["paths"]))

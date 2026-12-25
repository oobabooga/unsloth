"""m_prefix.py DUMPDIR: of each prompt, how much of the one before it is still its start (tokens to read again)."""
import glob, os, sys
from tokenizers import Tokenizer
W = os.environ["WORKSPACE"]; T = Tokenizer.from_file(next(p for p in (W + "/tok/tokenizer.json", W + "/temp/census-tokenizer/tokenizer.json") if os.path.exists(p))); n = lambda s: len(T.encode(s, add_special_tokens=False).ids)
prev = None; total = again = 0
for f in sorted(glob.glob(sys.argv[1] + "/*.txt")):
    s = open(f, encoding="utf-8").read()
    if prev is not None:
        k = len(os.path.commonprefix([prev, s])); new = n(s[k:]); total += new; sysend = s.find("<|im_end|>"); where = "system" if k < sysend else "chat"
        lost = n(prev[k:]); again += lost
        if lost > 300 or len(sys.argv) > 2: print(os.path.basename(f), f"read {new:6} of {n(s):6}, thrown away {lost:6}, breaks in {where}: {s[max(0,k-40):k+60]!r}")
    prev = s
print("TOTAL read", total, "thrown away", again)

"""KLD table from llama-perplexity logs. usage: report.py <LOGS> <tag>"""
import glob, os, re, sys

LOGS, TAG = sys.argv[1:3]


def grab(pat, s):
    m = re.search(pat, s, re.M)
    return m.group(1).strip() if m else "-"


print(f"\n### {TAG}\n")
print("| arm | PPL ± | mean KLD | max KLD | 99.9% KLD | same top % |")
print("|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{LOGS}/kld-{TAG}-*.log")):
    s = open(f, errors="replace").read()
    arm = os.path.basename(f)[len(f"kld-{TAG}-"):-4]
    ppl = grab(r"^Mean PPL\(Q\)\s*:\s*(.+)$", s)
    if ppl == "-":
        ppl = grab(r"Final estimate: PPL = (.+)$", s)
    cols = [grab(p, s) for p in (r"^Mean\s+KLD:\s*(.+)$", r"^Maximum KLD:\s*(.+)$", r"^99\.9%\s+KLD:\s*(.+)$", r"^Same top p:\s*(.+)$")]
    print("| " + " | ".join([arm, ppl] + cols) + " |")

"""argv: server log with AMD_LOG_LEVEL=4. Splits the kernel launches at each request and compares every request with the third one."""
import collections, difflib, re, sys
R, name = [], "?"
for l in open(sys.argv[1], "rb"):
    if b"launch_slot_" in l: R.append([]); continue
    if not R: continue
    l = l.decode(errors="replace")
    if "ShaderName" in l:
        m = re.search(r"ShaderName\s*:\s*(.+?)\s*$", l); name = m[1] if m else "?"
    elif "Dispatch Header" in l:
        m = re.search(r"grid=\[([^\]]*)\]", l); R[-1].append(name + " " + (m[1].replace(" ", "") if m else ""))
print("KSEQ requests", len(R), "launches", [len(r) for r in R])
if len(R) >= 4:
    print("KSEQ first equals third:", R[0] == R[2], " second equals fourth:", R[1] == R[3]); n = 0
    for a, b in ((R[0], R[2]), (R[1], R[3])):
        for d in difflib.unified_diff(a, b, lineterm="", n=1):
            n += 1
            if n < 60: print("  KSEQ", d[:260])
    for k, c in collections.Counter(R[2]).most_common(45): print("  KSEQ third", c, k[:230])

"""Reads the screen with tesseract and clicks through the first-start pages of the app: onboard_ws162.py [PROMPT]"""
import subprocess, sys, time, urllib.parse, urllib.request
def g(p): return urllib.request.urlopen("http://127.0.0.1:9444/" + p, timeout=60).read().decode()
def read(n):
    f = f"/out/{n}.png"; g("shot?f=" + f); t = subprocess.run(["tesseract", f, "-", "--psm", "11", "tsv"], capture_output=True, text=True).stdout; W = []
    for l in t.splitlines()[1:]:
        c = l.split("\t")
        if len(c) > 11 and c[11].strip() and float(c[10]) > 30: W.append((c[11].strip().lower().strip(".,?!:"), int(c[6]) + int(c[8]) // 2, int(c[7]) + int(c[9]) // 2))
    return W, " ".join(w[0] for w in W)
def click(w): g(f"click?x={w[1]}&y={w[2]}"); print("LIVE clicked", w, flush=True)
def last(W, t): m = [w for w in W if w[0] == t]; return m[-1] if m else None
ok = False
for k in range(1, 16):
    W, t = read(f"onboard-{k}"); print("LIVE page", k, t[:260], flush=True)
    if "help you today" in t or "how can i help" in t: ok = True; break
    if "engineering" in t and "marketing" in t: click(last(W, "engineering")); time.sleep(3); continue
    if "consultant" in t and "researcher" in t: click(last(W, "other") or last(W, "student")); time.sleep(3); continue
    if "select your role" in t: click(last(W, "role")); time.sleep(3); continue
    for c in ("skip", "later", "continue", "next", "started", "got", "done", "start", "agree", "accept", "allow", "ok"):
        w = last(W, c)
        if w: click(w); break
    else: print("LIVE dark button", g("dark"), flush=True)
    time.sleep(6)
print("LIVE chat page reached:", ok, flush=True)
if ok: g("click?x=2320&y=164"); time.sleep(1)
if ok and len(sys.argv) > 2:
    g("click?x=2320&y=164"); time.sleep(1); W, t = read("ready"); w = last(W, "today") or last(W, "help"); click(w); time.sleep(1); g("type?t=" + sys.argv[1]); time.sleep(1); g("shot?f=/out/typed.png"); g("key?k=Return")
    for i in range(1, 25):
        time.sleep(15); W, t = read(f"chat-{i:02d}"); print("LIVE chat", i, t[-160:], flush=True)
        if i > 3 and t == old: break
        old = t
# --- the Code tab: a small job with files and a command
if ok:
    g("click?x=524&y=44"); time.sleep(8); W, t = read("code-0"); print("LIVE code tab:", t[:300], flush=True)
    w = last(W, "describe") or last(W, "something") or last(W, "build")
    print("LIVE input", w, flush=True)
    if w: click(w); time.sleep(1)
    g("type?t=" + urllib.parse.quote("Write primes.py that prints the first ten primes, run it and show me the output")); time.sleep(1); g("shot?f=/out/code-typed.png"); g("key?k=Return"); old = ""
    for i in range(1, 21):
        time.sleep(15); W, t = read(f"code-{i:02d}"); print("LIVE code", i, t[-330:], flush=True)
        if "requires approval" in t and last(W, "note"):
            g(f"shot?f=/out/ask-{i:02d}.png"); n = last(W, "note"); g(f"click?x={n[1] + 304}&y={n[2]}"); print("LIVE allowed the command", flush=True); time.sleep(3)
        elif i > 5 and t == old: break
        old = t

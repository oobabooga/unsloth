"""slim_qa.py BACKEND JOBS: how often the answer is in what a first read of a long page shows, per variant of cut_matches.py"""
import sys, os, json, lzma, re, types, multiprocessing as mp, collections
B, J = sys.argv[1], int(sys.argv[2]); sys.path.insert(0, B); H = os.path.dirname(os.path.abspath(__file__))
import core.inference.turn_record
SRC = open(f"{B}/core/inference/cut_matches.py", encoding="utf-8").read(); D = json.load(lzma.open(H + "/slim_qa.json.xz", "rt"))
def one(s, *e):
    for a, b in e: assert s.count(a) == 1, a; s = s.replace(a, b)
    return s
E_ = ('_ENDINGS = ("ing", "ed", "er", "or", "ion", "ly", "e")', "_ENDINGS = ()"); A = ("if word in _FUNCTION_WORDS or word in _ASKING:", "if word in _FUNCTION_WORDS:"); P = ("_PAIR = 0.5", "_PAIR = 0"); L = ("_K1, _B = 1.2, 0.4", "_K1, _B = 1.2, 0"); X = ("[place for score, place in nsmallest(16, further) if -score > shown]", "[place for score, place in nsmallest(16, further) if score]")
V = {"as is": [], "no endings": [E_], "no asking words": [A], "no pairs": [P], "no length": [L], "no shown limit": [X], "no asking, no length": [A, L], "none of the four": [E_, A, P, L]}
norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))
def gold(shown, g):
    ans, b, a = g; t = f" {norm(shown)} "
    if isinstance(ans, list): return any(f" {norm(x)} " in t for x in ans if norm(x))
    return any(f" {norm(x)} " in t for x in (f"{b} {ans}", f"{ans} {a}") if norm(x) != norm(ans))
def job(a):
    name, ds, i = a; m = types.ModuleType("cm"); exec(compile(one(SRC, *(V[name] or [])), "cm", "exec"), m.__dict__) if name != "head only" else None; r = D[ds][i]; t = r["text"]; out = []
    for total, k in ((1000, 250), (2000, 500), (3600, 900), (5700, 1500)):
        if len(t) <= total: continue
        if name == "head only": out.append(gold(t[:total], r["gold"])); continue
        found = m.matches(t, total - k, r["q"], k) if hasattr(m, "matches") else m._joined(t, m._picked(t, m._best(t, total - k, r["q"]), k)); cost = sum(len(p) + 20 for _, p in found) + (60 if found else 0)
        out.append(gold(t[:total - cost] + "\n" + "\n".join(p for _, p in found), r["gold"]))
    return name, ds, i, out
if __name__ == "__main__":
    if os.environ.get("PLAIN"): V = {"as is": []}
    V["head only"] = None; R = {}
    with mp.get_context("fork").Pool(J) as pool:
        for n, ds, i, o in pool.imap_unordered(job, [(n, ds, i) for n in V for ds in D for i in range(len(D[ds]))], 8): R[n, ds, i] = o
    if os.environ.get("PLAIN"): json.dump({f"{ds} {i}": o for (n, ds, i), o in R.items() if n == "as is"}, open(os.environ["PLAIN"], "w"))
    for ds in D:
        for n in V:
            x = [v for i in range(len(D[ds])) for v in R[n, ds, i]]; b = [v for i in range(len(D[ds])) for v in R["as is", ds, i]]
            print(f"QA {ds:4} {n:22} {sum(x)} of {len(x)} = {100*sum(x)/len(x):.1f}% better {sum(p > q for p, q in zip(x, b))} worse {sum(p < q for p, q in zip(x, b))}")

"""layers.py DIR A.req:B.req ...: row 1045. Two recordings (poison.c, DUMP) layer by layer: relative distance of the layer output, and how many tokens chose other experts."""
import sys, numpy as np
K = 8
N = {}
def load(f):
    L, X = {}, {}
    with open(f, "rb") as h:
        while True:
            n = h.read(64)
            if len(n) < 64: break
            w, t = np.frombuffer(h.read(16), "<i8"); a = np.frombuffer(h.read(int(w*t*4)), "<f4").reshape(t, w); n = n.split(b"\0")[0].decode()
            if n != "result_output": (X if n.startswith("ffn_moe") else L).setdefault(int(n.split("-")[1]), []).append(a)
    for Z in (L, X):
        for k, v in Z.items(): w = max(a.shape[1] for a in v); Z[k] = [a.reshape(-1, w) for a in v]   # one token alone comes as [2048, 4, 1]
    g = [len(a) for a in L[min(L)]]; print("STEPS", f.split("/")[-1], g, flush=True); ones = next((i for i, x in enumerate(reversed(g)) if x > 1), len(g)); N[f] = sum(g) - min(ones, 7)   # 8 written tokens = 7 steps of one token after the prompt
    return tuple({k: np.concatenate(v) for k, v in Z.items()} for Z in (L, X))
D = sys.argv[1]; C = {}
for pair in sys.argv[2:]:
    a, b = pair.split(":")
    try:
        for x in (a, b):
            if x not in C: C[x] = load(D + "/" + x)
    except Exception as e: print("LAYERS %s FAILED %r" % (pair, e)); continue
    (LA, XA), (LB, XB) = C[a], C[b]; lay = sorted(set(LA) & set(LB)); na, nb = N[D + "/" + a], N[D + "/" + b]; n = min(na, nb); cut = lambda Z, m: {k: v[m - n:m] for k, v in Z.items() if len(v) >= m}; LA, XA, LB, XB = cut(LA, na), cut(XA, na), cut(LB, nb), cut(XB, nb); lay = sorted(set(LA) & set(LB))   # a later request may take its first tokens from a checkpoint: the ends of the prompts are compared
    hit = np.zeros(n, bool); tot = flips = 0; gaps = []; allg = []; rows = []
    for l in lay:
        if min(len(LA[l]), len(LB[l])) < n: continue   # the last layer computes only the rows that are asked for
        fl = np.zeros(n, bool)
        if l in XA and l in XB:
            x, y = XA[l][:n], XB[l][:n]; s = np.sort(x, 1)[:, ::-1]; gap = (s[:, K-1] - s[:, K]) / x.std(1); top = lambda z: np.sort(np.argpartition(-z, K, 1)[:, :K], 1)
            fl = (top(x) != top(y)).any(1); tot += n; flips += int(fl.sum()); gaps += list(gap[fl]); allg += list(gap)
        p, q = LA[l][:n].astype("f8"), LB[l][:n].astype("f8"); e = np.linalg.norm(p - q, axis=1) / np.linalg.norm(p, axis=1); hit |= fl; no = e[~hit]
        rows.append((l, np.median(e), e.max(), e[-1], fl.sum(), len(no), np.median(no) if len(no) else -1, no.max() if len(no) else -1, np.median(e[hit]) if hit.any() else -1))
    print("LAYERS %s: %d tokens; other experts in %d of %d token-layers (%.2f %%); gap between 8th and 9th expert where they changed: median %.4f, everywhere: median %.4f (standard deviations)" % (pair, n, flips, tot, 100*flips/max(tot, 1), np.median(gaps) if gaps else -1, np.median(allg) if allg else -1))
    for i, (l, m, mx, last, f, cn, mn, mxn, mh) in enumerate(rows):
        if i < 8 or i % 4 == 3 or i == len(rows) - 1: print("LAYERS   layer %2d: distance median %.1e largest %.1e last token %.1e | other experts here: %3d tokens | never so far: %3d tokens, median %.1e largest %.1e | the rest: median %.1e" % (l, m, mx, last, f, cn, mn, mxn, mh))

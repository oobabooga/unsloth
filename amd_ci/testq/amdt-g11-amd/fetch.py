"""Builds the slices of a plan by public range requests. python fetch.py PLAN.json.gz OUTDIR NAME..."""
import base64, concurrent.futures as cf, gzip, json, os, sys, time, requests
S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize = 32)); url = lambda r, f: f"https://huggingface.co/{r}/resolve/main/{f}"
def get(r, f, a = None, n = None):
    for i in range(8):
        try:
            x = S.get(url(r, f), headers = {} if a is None else {"Range": f"bytes={a}-{a+n-1}"}, timeout = 120); x.raise_for_status()
            if n is None or len(x.content) == n: return x.content
        except Exception as e: err = e; print("again", f, a, type(e).__name__, flush = True) if i > 2 else None
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"cannot read {f} at {a}")
def main(plan, out, names):
    D = json.load(gzip.open(plan, "rt"))
    for t in names:
        T0 = time.time(); d = f"{out}/{t}"; os.makedirs(d, exist_ok = True); tot = 0
        for k, v in D[t]["text"].items(): open(f"{d}/{k}", "w").write(v)
        for r, f in D[t]["copy"]: open(f"{d}/{f}", "wb").write(get(r, f))
        for fn, F in D[t]["files"].items():
            p = f"{d}/{fn}"; h = open(p, "wb"); h.write(base64.b64decode(F["head"])); h.truncate(F["size"])
            for o, b in F["inline"]: h.seek(o); h.write(base64.b64decode(b))
            h.close(); want = {}; runs = []
            for r, f, a, n, o, m in F["jobs"]: want.setdefault((r, f, a, m), []).append((n, o))
            for r, f, a, m in sorted(want):  # near ranges in one request; the bytes between them are dropped
                if runs and runs[-1][0] == (r, f) and 0 <= a - runs[-1][2] < 1 << 16 and a + m - runs[-1][1] < 48 << 20: runs[-1][2] = a + m; runs[-1][3].append((a, m))
                elif m: runs.append([(r, f), a, a + m, [(a, m)]])
            fd = os.open(p, os.O_WRONLY)
            def one(R):
                b = memoryview(get(*R[0], R[1], R[2] - R[1]))
                for a, m in R[3]:
                    x = bytes(b[a - R[1]:a - R[1] + m]); big = x * max(1, (32 << 20) // m)
                    for n, o in want[(*R[0], a, m)]:
                        for q in range(0, n, len(big)): os.pwrite(fd, big[:min(len(big), n - q)], o + q)
                return len(b)
            with cf.ThreadPoolExecutor(12) as x: tot += sum(x.map(one, runs))
            os.close(fd)
        print(f"SLICE {t} {sum(F['size'] for F in D[t]['files'].values())/1e9:.2f} GB, real sizes and types, {tot/1e9:.2f} GB read, in {time.time()-T0:.0f} s", flush = True)
if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3:])

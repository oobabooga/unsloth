#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""rep915.py WORK: does the kernel change of the public llama.cpp pull request 915 cost accepted drafts of Gemma-4-26B on gfx1151? x = published b13656-mix-852f67f source, rebuilt; pin = the same with the pull request. Rule and limit: dr.py."""
import concurrent.futures as cf, json, os, subprocess, tarfile, time, traceback, urllib.request
import dr, fix6 as F
O, W, V, void, log = F.O, F.W, F.V, F.void, F.log


def run(d, I, tag):
    pl = F.PL["g26"]; e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(pl["env"], LD_LIBRARY_PATH=d); f = open(O + "/srv_drafts_%s.log" % tag, "w"); s = subprocess.Popen([d + "/llama-server"] + [F.P(x[1:]) if x[0] == "@" else x for x in pl["argv"]] + ["--host", "127.0.0.1", "--port", str(F.PORT)], stdout=f, stderr=subprocess.STDOUT, env=e); R = []
    try:
        for _ in range(900):
            if s.poll() is not None: raise RuntimeError("server exit %s" % s.poll())
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % F.PORT, timeout=3)).get("status") == "ok": break
            except Exception: pass  # noqa: BLE001
            time.sleep(0.5)
        for i in I: z = F.chat(dr.prompt(F.TX, i), 200); R.append([z["prompt_n"], z["predicted_n"], z.get("draft_n_accepted") or 0, z.get("draft_n") or 0, z["predicted_ms"], [x[0] for x in z["lp"]]])
    finally: s.kill(); s.wait(); f.close()
    return R


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]; L = [f for f in F.F if f[1] != "a.tgz"] + [(F.HF + u + n, n, s) for u, n, s in F.M["g26"]]
    with cf.ThreadPoolExecutor(5) as e: R = list(e.map(lambda f: V.fetch(f[0], F.P(f[1]), f[2]), L))
    [log(*x) for x in R]; assert all(x[0] for x in R), "download"
    d = os.path.join(W, "bins", "r15"); tarfile.open(F.P("b.tgz")).extractall(d); bins = {"r15": d}; F.build(bins); assert not void, void; Q = {"x": [], "pin": [], "rep": []}
    for part, o in ((0, ("x", "pin")), (1, ("pin", "x"))):
        for a in o: t = time.time(); Q[a] += run(bins[a], range(64 * part, 64 * part + 64), "%s%d" % (a, part)); log(a, "part", part, "64 prompts in %.0f s" % (time.time() - t)); json.dump(Q, open(O + "/drafts.json", "w"))
        v, L = dr.judge(Q["x"], Q["pin"], "pull request 915 alone, g26"); print("\n".join(L), flush=True); open(O + "/SUMMARY.md", "w").write("void: %s\n\n" % void + "\n".join(L) + "\n")
        if v != "OPEN": break
    Q["rep"] = run(bins["x"], range(16), "rep"); n = "x against itself, first 16 prompts: texts equal %d of 16" % sum(a[5] == b[5] for a, b in zip(Q["x"], Q["rep"])); print(n, "| DRAFTS END", v, flush=True); open(O + "/SUMMARY.md", "a").write(n + "\n"); json.dump(Q, open(O + "/drafts.json", "w"))


if __name__ == "__main__":
    try: main()
    except Exception: log(traceback.format_exc()[-1500:]); open(O + "/SUMMARY.md", "a").write("void: ['crash']\n")  # noqa: BLE001

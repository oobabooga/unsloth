# proof under Windows: GGML_VK_FA_DIRECT_512=2 ("new") against unset ("off"), "same" = off started a second time (noise). Limits are fixed before the run.
import statistics as st
L3, L2, NEW = (7500, 31000, 57000), (7500, 31000), {"GGML_VK_FA_DIRECT_512": "2"}; os.environ.pop("GGML_VK_FA_DIRECT_512", None); PART = os.environ["VK_PART"]; BAD = []
def trio(key, lens, m=None):
    for rnd in range(3):
        o = [("off", None), ("new", NEW), ("same", None)]
        for n, e in (o if rnd % 2 == 0 else o[::-1]): arm(key + "_" + n, rnd, lens, e, m=m)
def get(u, f, h):
    x = fetch(u + f, os.path.join(W, f)); say(f, x == h)
    if x != h: raise SystemExit("sha " + f)
def med(a, k): v = [r[k] for r in R if r["arm"] == a and r.get(k) is not None]; return st.median(v) if v else None
def judge(key, lim, lens, direct):   # direct: does the new shader have to run in off / new
    for a in ("off", "new", "same"):
        rs = [r for r in R if r["arm"] == key + "_" + a]
        if len(rs) != 3 or any("error" in r for r in rs): BAD.append("%s_%s VOID: %d starts, errors %s" % (key, a, len(rs), [r["error"][:80] for r in rs if "error" in r]))
        elif any(bool(r["direct"]) != direct[a != "same" and a == "new"] for r in rs): BAD.append("%s_%s VOID: shader lines %s" % (key, a, [r["direct"] for r in rs]))
    for k in ["p%dk" % (n // 1000) for n in lens] + ["write"]:
        o, n, s = med(key + "_off", k), med(key + "_new", k), med(key + "_same", k)
        if not (o and n and s): BAD.append("%s %s no number" % (key, k)); continue
        ok = n / o >= lim[k]; say("LIMIT", key, k, "off %.1f new %.1f = %.3fx, same launch %.3fx, limit %.2f" % (o, n, n / o, s / o, lim[k]), "PASS" if ok else "FAIL"); ok or BAD.append("%s %s %.3f" % (key, k, n / o))
    o, n, s = (med(key + "_" + x, "card") for x in ("off", "new", "same"))
    if None in (o, n, s): BAD.append(key + " no memory number")
    else: say("LIMIT", key, "card MiB off %d new %d same %d" % (o, n, s), "PASS" if n - o <= 16 else "FAIL"); n - o <= 16 or BAD.append("%s memory +%d" % (key, n - o))
    for k in ["t%dk" % (n // 1000) for n in lens] + ["words"]: say("WORDS", key, k, {a: sorted({r.get(k) for r in R if r["arm"] == key + "_" + a}) for a in ("off", "new", "same")})
for a in range(1):
    if PART == "a":
        trio("e2b", L3); judge("e2b", {"p7k": 1.0, "p31k": 1.5, "p57k": 1.5, "write": 0.99}, L3, (False, True))
    else:
        Q = "Qwen3.5-4B-UD-Q4_K_XL.gguf"; say(Q, fetch("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/" + Q, os.path.join(W, Q)))
        G = "gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf"; get("https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", G, "2a1d26dfe6ea00a467940a5728316af6edb366bbdba950d65b85d232392fb658")
        lim = {"p7k": 0.98, "p31k": 0.98, "write": 0.98}
        trio("q35", L2, Q); judge("q35", lim, L2, (False, False)); trio("g26", L2, G); judge("g26", lim, L2, (True, True))
say("VERDICT", "PASS" if not BAD else "NOT PASSED: " + "; ".join(BAD))
if BAD: raise SystemExit(1)

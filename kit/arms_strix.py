# Strix Halo laptop: ggml-vulkan.dll of our test build in the public package. off = switch unset, new = GGML_VK_FA_DIRECT_512=2, pkg = the public library. Limits are fixed before the run.
import statistics as st
L3, L2, NEW = (7500, 31000, 57000), (7500, 31000), {"GGML_VK_FA_DIRECT_512": "2"}; os.environ.pop("GGML_VK_FA_DIRECT_512", None); BAD = []
x = os.path.join(W, "bin_vp", "test-backend-ops.exe"); have = os.path.exists(os.environ["VK_OPS"]); shutil.copy(os.environ["VK_OPS"], x) if have else BAD.append("no test-backend-ops.exe")
for n, e in (("off", {}), ("new", NEW)) if have else ():
    t = subprocess.run([x, "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT", "-p", "hsk=512"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, **e), cwd=os.path.dirname(x), timeout=600); t.stdout += t.stderr
    open(O + "/ops_%s.log" % n, "w", encoding="utf-8").write(t.stdout); p = (re.findall(r"(\d+)/(\d+) tests passed", t.stdout) or [("0", "1")])[-1]; ran = "selected direct512" in t.stdout
    say("OPSTEST", n, "rc", t.returncode, "new shader ran" if ran else "new shader did not run", "/".join(p)); (p[0] == p[1] and t.returncode == 0) or BAD.append("attention tests " + n)
def judge(key, lim, direct):
    M2 = lambda a, k: st.median([r[k] for r in R if r["arm"] == key + "_" + a and r.get(k) is not None] or [0])
    for a in ("off", "new"):
        rs = [r for r in R if r["arm"] == key + "_" + a]
        if not rs or any("error" in r or bool(r["direct"]) != direct[a == "new"] for r in rs): BAD.append("%s %s VOID %s" % (key, a, [(r.get("error"), r["direct"]) for r in rs]))
    for k, l in lim.items():
        o, n = M2("off", k), M2("new", k); ok = o and n / o >= l; say("LIMIT", key, k, "off %.1f new %.1f = %.3fx, limit %.2f" % (o, n, n / o if o else 0, l), "PASS" if ok else "FAIL"); ok or BAD.append("%s %s" % (key, k))
    o, n = M2("off", "card"), M2("new", "card"); ok = o and n - o <= 16; say("LIMIT", key, "server's graphics memory MiB off %d new %d" % (o, n), "PASS" if ok else "FAIL"); ok or BAD.append(key + " memory")
    for k in ("t7k", "t31k", "t57k", "words"): say("WORDS", key, k, {a: sorted({str(r.get(k)) for r in R if r["arm"] == key + "_" + a}) for a in ("pkg", "off", "new")})
arm("e2b_pkg", 0, L3)
for i in range(3):
    for n, e in ((("off", None), ("new", NEW)) if i % 2 == 0 else (("new", NEW), ("off", None))): arm("e2b_" + n, i, L3, e, b="vp")
judge("e2b", {"p7k": 1.0, "p31k": 1.5, "p57k": 1.5, "write": 0.99}, (False, True))
for key, u, f, h, d in (("q35", "unsloth/Qwen3.5-4B-GGUF/resolve/main/", "Qwen3.5-4B-UD-Q4_K_XL.gguf", "b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7", (False, False)), ("g26", "unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", "gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf", "2a1d26dfe6ea00a467940a5728316af6edb366bbdba950d65b85d232392fb658", (True, True))):
    if fetch("https://huggingface.co/" + u + f, os.path.join(W, f)) != h: BAD.append("sha " + f); continue
    for i in range(3):
        for n, e in ((("off", None), ("new", NEW)) if i % 2 == 0 else (("new", NEW), ("off", None))): arm(key + "_" + n, i, L2, e, b="vp", m=f)
    judge(key, {"p7k": 0.98, "p31k": 0.98, "write": 0.98}, d)
say("VERDICT", "PASS" if not BAD else "NOT PASSED: " + "; ".join(BAD))
if BAD: raise SystemExit(1)

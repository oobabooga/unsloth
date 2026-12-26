"""R29g: matmul per weight type through test builds of the engine's ggml, arms there and back. pod.py WORK ORDER [cm]: cm = also with cooperative matrix off"""
import array, json, os, subprocess, sys, time
from pathlib import Path
W = Path(sys.argv[1]).resolve(); ORDER = sys.argv[2]; O = W / "out"; O.mkdir(parents=True, exist_ok=True); OFF = {"GGML_VK_DISABLE_COOPMAT": "1", "GGML_VK_DISABLE_COOPMAT2": "1"}; CM = "cm" in sys.argv[3:]
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD")) and not k.startswith("GGML_VK_")}
for a in sorted(set(ORDER) - {"B"}):   # B = A with the integer path off by its variable = the ordinary shader
    if (W / f"r29g_{a}" / "libggml-vulkan.so").exists(): continue
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(W / f"{a}.tgz"), f"https://github.com/danielhanchen/sd-cpp-staging/releases/download/r29g-bins/r29g_{a}.tgz"], check=True, env=ENV); subprocess.run(["tar", "-xzf", str(W / f"{a}.tgz"), "-C", str(W)], check=True)
bad = 0; R = []
def lib(a):
    d = W / f"r29g_{'A' if a == 'B' else a}"
    for n in ("ggml-base", "ggml"):
        if not (d / f"lib{n}.so.0").exists(): (d / f"lib{n}.so.0").symlink_to(d / f"lib{n}.so")
    return d
for mode, env in ([("as_is", {}), ("cm_off", OFF)] if CM else [("as_is", {})]):
    for i, a in enumerate(ORDER):
        d = lib(a); j = O / f"{mode}_{i}{a}.json"; t = time.time()
        q = subprocess.run([sys.executable, str(W / "mm.py"), str(d / "libggml-vulkan.so"), str(d), str(j), os.environ.get("MM_TOKENS", "8192")], env={**ENV, **env, **({"GGML_VK_DISABLE_INTEGER_DOT_PRODUCT": "1"} if a == "B" else {}), "LD_LIBRARY_PATH": str(d), "MM_SECONDS": os.environ.get("MM_SECONDS", "90")}, capture_output=True, text=True, timeout=400)
        m = json.loads(j.read_text()) if j.exists() else {}; bad += q.returncode != 0
        R.append(dict(mode=mode, arm=a, rc=q.returncode, s=round(time.time() - t), cut=m.get("cut"), dev=[x[-200:] for x in (q.stderr + q.stdout).splitlines() if "matrix cores" in x][:1], median=m.get("block_ms"), min=m.get("min_ms"), sha=m.get("sha"), tail=None if q.returncode == 0 else (q.stdout + q.stderr)[-900:])); print(json.dumps(R[-1]), flush=True); (O / "all.json").write_text(json.dumps(R, indent=1))
    first = {a: next((r["sha"] for r in R if r["arm"] == a and r["mode"] == mode and r["sha"]), {}) for a in ORDER}; i0 = ORDER.index("A") if "A" in ORDER else 0
    for a in sorted(set(ORDER) - {"A"}):
        diff = [k for k in first.get("A", {}) if first["A"][k] != first[a].get(k)]; e = {}
        for ty in {k.split(":")[0] for k in diff}:
            x, y = array.array("f"), array.array("f"); x.frombytes((O / f"{mode}_{i0}A.{ty}.bin").read_bytes()); y.frombytes((O / f"{mode}_{ORDER.index(a)}{a}.{ty}.bin").read_bytes()); e[ty] = sum((p - q) ** 2 for p, q in zip(x, y)) / sum(p * p for p in x)
        print("SAME AS A" if not diff else "DIFFERS", mode, a, diff, e, flush=True)
    for a in sorted(set(ORDER) - {"B"}):   # against ggml's CPU result
        d = lib(a); q = subprocess.run([str(d / "test-backend-ops"), "test", "-o", "MUL_MAT,MUL_MAT_ID", "-p", "q2_K"], cwd=d, env={**ENV, **env, "LD_LIBRARY_PATH": str(d)}, capture_output=True, text=True, timeout=300)
        t = q.stdout + q.stderr; (O / f"ops_{mode}_{a}.log").write_text(t); print("OPS", mode, a, "rc", q.returncode, "OK lines", t.count("OK"), "FAIL lines", t.count("FAIL"), [x for x in t.splitlines() if "tests passed" in x], flush=True); bad += q.returncode != 0
for f in O.glob("*.bin"): f.unlink()
print("VERDICT", "bad" if bad else "ran", flush=True); sys.exit(3 if bad else 0)

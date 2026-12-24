"""python checks.py TREE OUT [conv]: gradients (two runs with the convolution, one with the default) and save / merge / reload.
With `conv` the default must keep the convolution (NVIDIA)."""
import json, os, re, subprocess, sys
tree, out = (os.path.abspath(p) for p in sys.argv[1:3]); expect_conv = "conv" in sys.argv[3:]; here = os.path.dirname(os.path.abspath(__file__)); rc = 0; rows = []
os.makedirs(out, exist_ok=True)
def go(tag, *a, **env):
    global rc
    e = dict(os.environ, PYTHONUTF8="1", HF_HUB_DISABLE_PROGRESS_BARS="1", **env); e["PYTHONPATH"] = os.pathsep.join([tree] + ([os.environ["ZOO"]] if os.environ.get("ZOO") else []))
    for v in ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR"): e[v] = os.path.join(out, "mi", v); os.makedirs(e[v], exist_ok=True)
    w = os.path.join(out, "w_" + tag); os.makedirs(w, exist_ok=True)
    p = subprocess.run([sys.executable, "-u", os.path.join(here, "grads.py"), *a], env=e, cwd=w, capture_output=True, text=True, encoding="utf-8", errors="replace"); t = p.stdout + p.stderr
    open(os.path.join(out, tag + ".log"), "w", encoding="utf-8").write(t); print("== %s rc=%d" % (tag, p.returncode), flush=True); rc |= p.returncode != 0
    for l in t.splitlines():
        if re.match("GRADRUN|GRADCMP|SAVE", l): print(l, flush=True); rows.append(json.loads(l.split(" ", 1)[1]))
    if p.returncode: print(t[-3000:], flush=True)
for kind in ("lora", "full"):
    f = lambda x: os.path.join(out, f"{kind}_{x}.pt")
    go(kind + "_conv1", "run", kind, f("conv1"), UNSLOTH_PATCH_EMBED_LINEAR="0"); go(kind + "_conv2", "run", kind, f("conv2"), UNSLOTH_PATCH_EMBED_LINEAR="0"); go(kind + "_default", "run", kind, f("default"))
    if rows and rows[-1].get("kind") == kind:
        ok = any(rows[-1]["matmul"].values()) != expect_conv and bool([k for k in rows[-1]["conv_ops"] if "conv" in k]) == expect_conv; print("ROUTE", kind, "default takes the", "convolution" if expect_conv else "matmul", "OK" if ok else "WRONG", flush=True); rc |= not ok
    go(kind + "_AA", "cmp", f("conv1"), f("conv2"), kind + " conv against conv"); go(kind + "_AB", "cmp", f("conv1"), f("default"), kind + " conv against default")
    for x in ("conv1", "conv2", "default"): os.path.exists(f(x)) and os.remove(f(x))
go("save_conv", "save", os.path.join(out, "s_conv"), UNSLOTH_PATCH_EMBED_LINEAR="0"); go("save_default", "save", os.path.join(out, "s_default"))
s = [r for r in rows if "state_dict" in r]; same = len(s) == 2 and s[0]["state_dict"] == s[1]["state_dict"] and s[0]["files"] == s[1]["files"]; print("SAVE_LAYOUT_SAME", same, flush=True); rc |= not same
import shutil; [shutil.rmtree(os.path.join(out, x), ignore_errors=True) for x in ("s_conv", "s_default", "mi")]
print("CHECKS_DONE", rc, flush=True); sys.exit(int(rc))

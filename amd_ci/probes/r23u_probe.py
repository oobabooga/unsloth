#!/usr/bin/env python3
"""Weights that change in memory when they go card -> RAM -> card: a torch-only stress and the real Studio path on one machine."""
import argparse, glob, json, os, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; E = os.environ
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--stress", default = "default:move staging:move stay:stay free:move default:move"); p.add_argument("--seconds", default = "330"); p.add_argument("--real", default = "Qtg:a1,cyc Stg:a1,cyc Pfg:a1,cyc")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "stress": [], "real": None}; T0 = time.time()
def save(): r["min"] = round((time.time() - T0) / 60, 1); out.write_text(json.dumps(r, indent = 1))
def read(f):
    try: return Path(f).read_text().strip()[:300]
    except Exception as e: return type(e).__name__
if a.state == "head":
    r["machine"] = {"uname": list(os.uname())[2:4], "swaps": read("/proc/swaps"), "cmdline": read("/proc/cmdline"), **{f: read(f) for f in ["/sys/module/amdgpu/version", "/sys/module/ttm/parameters/pages_limit", "/sys/module/amdgpu/parameters/vm_fragment_size", "/sys/module/amdgpu/parameters/gttsize", "/sys/module/zswap/parameters/enabled", "/sys/kernel/mm/transparent_hugepage/enabled", "/sys/kernel/mm/transparent_hugepage/defrag", "/proc/sys/vm/swappiness", "/proc/sys/vm/compaction_proactiveness", "/proc/pressure/memory", "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.swap.max"]}, "kfd_proc": glob.glob("/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms")[:4]}
    try:
        import resource; r["machine"]["memlock"] = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        import torch; L = Path(torch.__file__).parent / "lib"; r["machine"]["torch"] = [torch.__version__, torch.version.hip]; r["machine"]["flags"] = {}
        for so in {str(Path(l.split()[-1]).resolve()) for l in open("/proc/self/maps") if "amdhip64" in l or "hsa-runtime" in l}:
            d = open(so, "rb").read(); r["machine"]["flags"][so] = [k for k in ("GPU_PINNED_MIN_XFER_SIZE", "GPU_PINNED_XFER_SIZE", "GPU_SKIP_PIN_UNDER_PRESSURE", "HSA_USERPTR_FOR_PAGED_MEM", "HSA_SVM_FOR_PAGED_MEM") if k.encode() in d]
    except Exception as e: r["machine"]["error"] = repr(e)[:300]
    print("MACHINE", json.dumps(r["machine"]), flush = True); save()
    for n, spec in enumerate(a.stress.split()):
        name, mode = spec.split(":"); f = out.with_name(f"stress_{n}{name}.json"); bs = out.with_name(f"ballast_{n}.jsonl"); x = {"arm": name, "mode": mode}; bal = None
        env = dict(E, **({"GPU_PINNED_MIN_XFER_SIZE": "4194304"} if name == "staging" else {}))
        try:
            if name != "free":
                bal = subprocess.Popen([sys.executable, str(H / "r22s/gpu_ballast.py"), "--left", "29148", "--state", str(bs)], stdout = subprocess.PIPE, text = True)
                if bal.stdout.readline().strip() != "READY": raise RuntimeError("no ballast: " + read(bs))
            q = subprocess.run([sys.executable, str(H / "r23u_stress.py"), "--mode", mode, "--seconds", a.seconds if name != "free" else "120", "--out", str(f)] + (["--no-pressure"] if name == "free" else []), env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 1500); x["rc"] = q.returncode; print(f"== stress {n} {name} {mode}\n" + q.stdout[-9000:], flush = True)
        except Exception as e: x["error"] = repr(e)[:400]
        finally:
            if bal: bal.kill(); bal.wait()
        x["ballast"] = read(bs) if bs.exists() else None
        if f.exists():
            d = json.loads(f.read_text()); x.update(cycles = len(d["cycles"]), selftest = bool(d.get("selftest")), bad_cycles = [[q["c"], q["way"], len(q["card_bad"]), sum(b["wrong_words"] for b in q["card_bad"]), len(q["host_bad"]) if "host_bad" in q else None] for q in d["cycles"] if q["card_bad"] or q.get("host_bad") or q["at_start"]], swapped_mib = [q["delta"]["pswpout"] >> 8 for q in d["cycles"]], evicted_ms = [q["delta"]["evicted_ms"] for q in d["cycles"]], low = [q["low_available"] for q in d["cycles"]])
        r["stress"].append(x); print("STRESS", json.dumps(x), flush = True); save(); time.sleep(5)
    if a.real != "none":
        f = out.with_name("real.json"); q = subprocess.run([sys.executable, str(H / "r23u_real.py"), "--state", "head", "--checkout", a.checkout, "--out", str(f), "--arms", a.real], env = dict(E, R22S_LIMIT_MIN = "110"), timeout = 8400); r["real_rc"] = q.returncode
        try: d = json.loads(f.read_text()); r["real"] = [{"arm": x["arm"], "error": x.get("error"), "steps": {k: [v.get("s"), str(v.get("error"))[:200]] for k, v in x["steps"].items()}, "moved": [l[:200] for l in x.get("events", []) if "moved " in l], "pages": [h for h in x.get("hooks", []) if h["kind"] == "pages"]} for x in d["runs"]]; r["real_error"] = d.get("error")
        except Exception as e: r["real_error"] = repr(e)[:300]
save(); print("R23U_DONE", r.get("min"), flush = True)

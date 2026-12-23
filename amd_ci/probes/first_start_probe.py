#!/usr/bin/env python3
"""First-start INT8 kernel builds: check verdicts, compiles left for the check, early start, Stop wait, small PC."""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

CHILD = r'''
import inspect, json, os, sys, threading, time
sys.path.insert(0, sys.argv[1]); step = sys.argv[2]; cpus = int(os.environ.get("PROBE_CPUS", "0"))
if cpus and hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:cpus]))
if cpus:
    os.cpu_count = lambda: cpus
out = {"step": step, "cpu_count": os.cpu_count()}
try:
    import torch, triton
    import triton.compiler as J
    out["hip"] = torch.version.hip; out["triton"] = triton.__version__
    log = []
    real = J.compile
    def spy(*a, **k):
        t = time.perf_counter()
        try: return real(*a, **k)
        finally: log.append((threading.current_thread().name, round(time.perf_counter() - t, 3)))
    J.compile = spy
    from core.inference import diffusion_int8_attention as A, diffusion_int8_gemm as G
    from core.inference import diffusion_native_w8a8_rdna as R
    out["impl"] = A.implementation(0, 128)
    torch.zeros(1, device="cuda")
    dev = torch.device("cuda", 0)
    early = step.startswith("early")
    if early:
        kw = {"attention": (32, 128)} if "attention" in inspect.signature(G.start_early_probe_prewarm).parameters else {}
        t = time.perf_counter()
        out["started"] = G.start_early_probe_prewarm(0, rotated=True, producer=False, **kw)
        if step == "early_stop":
            time.sleep(1.0)
            t = time.perf_counter()
            if "cancel" in inspect.signature(G.join_early_probe_prewarm).parameters: G.join_early_probe_prewarm(cancel=True)
            else: G.join_early_probe_prewarm()
            out["stop_wait_s"] = round(time.perf_counter() - t, 2)
        else:
            G.join_early_probe_prewarm(0)
            out["early_s"] = round(time.perf_counter() - t, 2)
        out["early_compiles"] = len(log)
        out["left_running"] = [x.name for x in threading.enumerate() if x.name.startswith("unsloth")]
    if True:
        n = len(log); t = time.perf_counter()
        found = A._check(dev, torch.bfloat16, 32, 128, None, True, "triton")
        out["check_s"] = round(time.perf_counter() - t, 2)
        out["check_compiles"] = len(log) - n
        out["check_main_thread_compiles"] = sum(name == "MainThread" for name, _ in log[n:])
        out["verdict"] = found
        t = time.perf_counter(); out["parity_ok"] = R.prepare(dev); out["prepare_s"] = round(time.perf_counter() - t, 2)
        out["parity"] = R.state()
    out["compile_cpu_s"] = round(sum(s for _, s in log), 1)
    try:
        import resource; out["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except ImportError: pass
    out["peak_gpu_mib"] = torch.cuda.max_memory_allocated() >> 20
except BaseException as e:
    import traceback; out["error"] = traceback.format_exc()[-1500:]
open(sys.argv[3], "w").write(json.dumps(out, default=str))
'''
STEPS = [("check", {}), ("check_serial", {"UNSLOTH_NATIVE_INT8_RDNA_PARALLEL_BUILD": "0"}), ("early", {}), ("early_stop", {}),
         ("early_4cpu", {"PROBE_CPUS": "4"}), ("early_stop", {"PROBE_CPUS": "4"}), ("early_2cpu", {"PROBE_CPUS": "2"}),
         ("early", {}), ("check", {})]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True)
    a, _ = ap.parse_known_args()
    back = Path(a.checkout).resolve() / "studio" / "backend"; steps = []
    for name, env in STEPS:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "o.json"; s = Path(d) / "child.py"; s.write_text(CHILD)
            e = dict(os.environ, TRITON_CACHE_DIR=str(Path(d) / "tc"), UNSLOTH_STUDIO_HOME=str(Path(d) / "home"), **env)
            t = time.time(); p = subprocess.run([sys.executable, str(s), str(back), name, str(f)], env=e, capture_output=True, text=True, timeout=600)
            r = json.loads(f.read_text()) if f.exists() else {"error": (p.stdout + p.stderr)[-1500:]}
            r.update(env=env, wall_s=round(time.time() - t, 1)); steps.append(r)
    Path(a.out).write_text(json.dumps({"steps": steps}, indent=1))
main()

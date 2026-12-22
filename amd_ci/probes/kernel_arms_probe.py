#!/usr/bin/env python3
"""Run and time every kernel file under kernel_arms/<arm>/ on this GPU, one process each, in shuffled order.

base = pass 0, head = pass 1 on the same card: the two passes give the noise. The checkout is not used.
    kernel_arms_probe.py --state base --checkout X --out obs.json [--budget-min 52] [--check-only --jobs 3]
"""
import argparse, glob, importlib.util, json, os, random, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def child(path, task, check_only=False):
    import faulthandler; faulthandler.dump_traceback_later(float(os.environ.get("ARMS_DUMP_S", 200)), exit=True)
    import torch
    torch.manual_seed(0); d, h = "cuda", torch.float16
    R = lambda *s, dt=h, k=1.0: (torch.randn(*s, device=d) * k).to(dt)
    if task == "rmsnorm":
        x, w, dy, eps = R(8192, 4096), R(4096, k=.1) + 1, R(8192, 4096, k=.1), 1e-6; args = (x, w, dy, eps)
        def ref():
            X, W = x.float().requires_grad_(), w.float().requires_grad_()
            y = X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + eps) * W; (y * dy.float()).sum().backward(); return y.detach(), X.grad, W.grad
        name = "rmsnorm_fwd_bwd"
    elif task == "lora":
        x, W, A, B = R(8192, 4096), R(4096, 4096, k=.02), R(16, 4096, k=.02), R(4096, 16, k=.02); args = (x, W, A, B, 2.0)
        ref = lambda: (x.float() @ W.float().T + 2.0 * ((x.float() @ A.float().T) @ B.float().T),); name = "lora_linear"
    else:
        x, Wq, sc = R(2048, 4096), torch.randint(0, 256, (4096, 2048), device=d, dtype=torch.uint8), (torch.rand(4096, 128, device=d) * .01 + .002).to(h); args = (x, Wq, sc)
        def ref():
            w = torch.stack((Wq & 15, Wq >> 4), -1).view(4096, 4096).float() - 8
            return (x.float() @ (w * sc.float().repeat_interleave(32, 1)).T,)
        name = "q4_linear"
    want = ref(); torch.cuda.synchronize()
    if path == "torch":
        fn = lambda *a: ref()
        if task == "lora": fn = lambda x, W, A, B, s: x @ W.T + s * ((x @ A.T) @ B.T)
    else:
        sp = importlib.util.spec_from_file_location("k", path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); fn = getattr(m, name)
    t0 = time.time(); got = fn(*args); torch.cuda.synchronize(); first = time.time() - t0
    got = got if isinstance(got, (tuple, list)) else (got,)
    err = max(float((g.float() - w).norm() / w.norm()) for g, w in zip(got, want, strict=True))
    if check_only: print(json.dumps({'err': err, 'first_s': first})); return
    for _ in range(5): fn(*args)
    torch.cuda.synchronize(); t0 = time.perf_counter(); fn(*args); torch.cuda.synchronize(); n = max(5, min(200, int(.4 / max(time.perf_counter() - t0, 1e-5))))
    bl = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(n): fn(*args)
        torch.cuda.synchronize(); bl.append((time.perf_counter() - t0) / n * 1e3)
    print(json.dumps({"err": err, "ms": statistics.median(bl), "spread": (max(bl) - min(bl)) / min(bl), "first_s": first}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="base"); ap.add_argument("--checkout"); ap.add_argument("--out", required=True)
    ap.add_argument("--budget-min", type=float, default=30); ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--check-only", action="store_true"); ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--kernels", default=f"{HERE}/kernel_arms")
    ap.add_argument("--warm", type=int, default=12, help="first compile every kernel, N at a time, so self-tuning kernels do not spend the timed passes compiling")
    ap.add_argument("--warm-timeout", type=int, default=240)
    a = ap.parse_args()
    probe = "import torch, triton; p = torch.cuda.get_device_properties(0); print(torch.__version__, triton.__version__, torch.version.hip, p.name, p.total_memory >> 30)"
    env = lambda: subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    e, installed = env(), ""
    if e.returncode and "No module named 'triton'" in e.stderr:
        i = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "triton"], capture_output=True, text=True)
        installed = (i.stdout + i.stderr)[-300:]; e = env()
    obs = {"env": e.stdout.strip() or e.stderr[-400:], "installed": installed, "results": {}, "skipped": []}
    print(obs["env"], installed, flush=True)
    files = sorted(glob.glob(f"{os.path.abspath(a.kernels)}/*/*.py"))
    jobs = [("/".join(f.split("/")[-2:]), f, os.path.basename(f).split("_")[0]) for f in files]
    jobs += [(f"torch/{t}", "torch", t) for t in sorted({j[2] for j in jobs})]
    random.Random(a.state).shuffle(jobs); t0 = time.time()
    save = lambda: open(a.out, "w").write(json.dumps(obs, indent=1))
    if a.warm and a.state == "base":
        def warm(j):
            t = time.time()
            try: q = subprocess.run([sys.executable, os.path.abspath(__file__), "child", j[1], j[2], "check"], capture_output=True, text=True, timeout=a.warm_timeout); r = f"{q.returncode} {q.stdout.strip()[-90:]} {q.stderr.strip()[-700:] if q.returncode else str()}"
            except subprocess.TimeoutExpired: r = "timeout"
            print(f"[warm {time.time()-t0:.0f}s] {j[0]} rc={r} took {time.time()-t:.0f}s", flush=True)
        with ThreadPoolExecutor(a.warm) as ex: list(ex.map(warm, jobs))
        for f in glob.glob(os.path.expanduser(os.environ.get("TRITON_CACHE_DIR", "~/.triton/cache")) + "/**/*.autotune.json", recursive=True): os.remove(f)
        t0 = time.time()
    def one(j):
        key, path, task = j
        if time.time() - t0 > a.budget_min * 60: obs["skipped"].append(key); return
        try:
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "child", path, task, "check" if a.check_only else "time"], capture_output=True, text=True, timeout=a.timeout)
            o = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"fail": r.stderr.strip()[-900:]}
        except subprocess.TimeoutExpired as x: o = {"fail": f"timeout {a.timeout} s"}
        except (ValueError, IndexError) as x: o = {"fail": f"no result: {x}"}
        obs["results"][key] = o; save(); print(f"[{time.time()-t0:.0f}s] {key} {json.dumps(o)[-900:]}", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex: list(ex.map(one, jobs))
    save(); return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]: child(sys.argv[2], sys.argv[3], sys.argv[4] == "check")
    else: sys.exit(main())

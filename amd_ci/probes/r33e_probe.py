#!/usr/bin/env python3
"""Does a Python process that used the Radeon under Windows end after its last line? Each start is a new process; one that still lives 25 s after its last line gets the stacks of all threads (Python by faulthandler, native by StackWalk64)."""
import argparse, ctypes, json, os, subprocess, sys, tempfile, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 20)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
D = out.parent / "r33e"; D.mkdir(exist_ok = True); BE = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; WAIT = 25

CHILD = r'''
import faulthandler, os, sys, threading, time
kind, mark, dump = sys.argv[1:4]; rest = sys.argv[4:]
f = open(dump, "w", encoding = "utf-8")
def end():
    faulthandler.dump_traceback_later(20, exit = False, file = f)
    open(mark, "w").write("%f %s" % (time.time(), [(t.name, t.daemon) for t in threading.enumerate()]))
if kind == "hold":  # the self-test: a thread that never ends
    threading.Thread(target = threading.Event().wait, name = "holds").start(); end(); sys.exit(0)
if kind == "pytest":
    import pytest
    rc = int(pytest.main(["-q", "-p", "no:cacheprovider", "-p", "no:faulthandler", *rest])); end(); sys.exit(rc)
if kind.startswith("rep"):
    import torch
    if kind == "rep":
        import torchvision
    gpu = torch.device("cuda")
    layers = [torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 1024)) for _ in range(12)]
    host = [{t: t.data.pin_memory() for t in layer.parameters()} for layer in layers]
    side = torch.cuda.Stream()

    def fetch(i):
        with torch.cuda.stream(side):
            for t, h in host[i].items():
                t.data = h.to(gpu, non_blocking=True)

    with torch.inference_mode():
        for _ in range(8):
            x = torch.randn(8, 1024, device=gpu)
            fetch(0)
            for i, layer in enumerate(layers):
                side.synchronize()
                if i + 1 < len(layers):
                    fetch(i + 1)
                x = layer(x)
                for t, h in host[i].items():
                    t.data.record_stream(torch.cuda.current_stream())
                    t.data = h
            x.sum().item()
    end(); sys.exit(0)
if kind == "train":  # Studio's own image training child, one small random SDXL, two steps
    sys.path.insert(0, os.getcwd()); import queue, json
    from PIL import Image
    T = os.path.dirname(dump); os.makedirs(T + "/pics", exist_ok = True)
    for i in range(2): Image.effect_noise((64, 64), 60 + i).convert("RGB").save(T + "/pics/%d.png" % i)
    from core.training.diffusion_training_service import _run_diffusion_child
    ev = queue.Queue(); _run_diffusion_child(event_queue = ev, stop_queue = queue.Queue(), config = dict(base_model = T + "/tinyxl", model_family = "sdxl", data_dir = T + "/pics", output_dir = dump + ".lora", instance_prompt = "noise", resolution = 64, train_steps = 6, train_batch_size = 1, lora_rank = 4, mixed_precision = "bf16"))
    g = []
    while not ev.empty(): g.append(ev.get())
    print("events", [e.get("type") for e in g][-4:], [str(e.get("message"))[:400] for e in g if e.get("type") == "error"], "torchvision" in sys.modules); end(); sys.exit(0)
import torch
if kind == "stream_notv": sys.modules["torchvision"] = None
if kind != "import":
    c = torch.device("cuda"); x = torch.randn(1024, 1024, device = c); (x @ x).sum().item()
if kind == "pinned":
    s = torch.cuda.Stream(); keep = []
    for _ in range(60):
        h = torch.randn(1024, 1024).pin_memory()
        with torch.cuda.stream(s): g = h.to(c, non_blocking = True)
        torch.cuda.current_stream().wait_stream(s); g.record_stream(torch.cuda.current_stream()); x = x + g; keep.append(h)
    x.sum().item()
if kind == "triton_import": import triton; print("triton", triton.__version__)
if kind == "triton":  # one kernel of its own, new source each time, so that it is really compiled
    import triton, triton.language as tl
    @triton.jit
    def add(x, y, n, B: tl.constexpr, K: tl.constexpr):
        o = tl.program_id(0) * B + tl.arange(0, B); m = o < n; tl.store(y + o, tl.load(x + o, mask = m) * K, mask = m)
    v = torch.ones(4096, device = c); q = torch.empty_like(v); add[(16,)](v, q, 4096, 256, time.time_ns() % 1000003 + 2); print("triton", triton.__version__, q[0].item())
if kind == "compile":
    n = 64 + time.time_ns() % 4096; e = torch.nn.Sequential(torch.nn.Linear(n, 128), torch.nn.GELU(), torch.nn.LayerNorm(128), torch.nn.Linear(128, n)).to(c); g = torch.compile(e); print("compiled", [g(torch.randn(8, n, device = c)).sum().item() for _ in range(3)])
if kind.startswith(("stream", "worker")):
    from diffusers.hooks import apply_group_offloading
    class M(torch.nn.Module):
        def __init__(s): super().__init__(); s.blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 1024)) for _ in range(12)])
        def forward(s, x):
            for b in s.blocks: x = b(x)
            return x
    m = M(); apply_group_offloading(m, onload_device = c, offload_device = torch.device("cpu"), offload_type = "block_level", num_blocks_per_group = 1, use_stream = kind != "stream_nostream", record_stream = kind not in ("stream_norec", "stream_nostream"))
    def go():
        with torch.inference_mode():
            for _ in range(8): m(torch.randn(8, 1024, device = c)).sum().item()
    if kind.startswith("stream"): go()
    else: t = threading.Thread(target = go); t.start(); t.join()
    if kind == "stream_sync": torch.cuda.synchronize()
    if kind == "stream_clean":
        import gc
        torch.cuda.synchronize(); del m; gc.collect(); torch.cuda.empty_cache(); getattr(torch._C, "_host_emptyCache", lambda: 0)()
    if kind in ("stream_studio", "stream_studio_term"):  # how Studio's server leaves today, from its own file; and the same with TerminateProcess
        sys.path.insert(0, os.getcwd()); from utils import gpu_exit_drain as g
        end(); g.drain_gpu_before_exit(0); (g._terminate_current_process if kind.endswith("term") else os._exit)(0)
    if kind == "stream_os_exit": end(); os._exit(0)
    if kind in ("stream_server", "stream_save", "stream_worker"):  # the functions that Studio's server and its worker end with
        os.environ.setdefault("UNSLOTH_STUDIO_HOME", os.path.dirname(dump)); sys.path.insert(0, os.getcwd())
        if kind == "stream_worker":
            from core.inference import worker as w
            import multiprocessing as mp; o = mp.get_context("spawn").Queue(); o.put("bye"); end(); w._exit_after_shutdown(o)
        import run
        if kind == "stream_save":  # a save that is still under way: 40 pieces in 4 s, as asyncio.to_thread runs it
            from concurrent.futures import ThreadPoolExecutor
            def save_():
                with open(dump + ".save", "wb") as g:
                    for _ in range(40): g.write(b"x" * (1 << 20)); g.flush(); time.sleep(0.1)
            ThreadPoolExecutor(1).submit(save_); time.sleep(0.3)
        end(); run._exit_without_finalizing()
end()
'''


def native(pid):
    """[(thread id, [module!name+offset, ...])] of another process, with what Windows itself has (dbghelp.dll)."""
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error = True); d = ctypes.WinDLL("dbghelp"); ps = ctypes.WinDLL("psapi"); V, Q, U = ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulong
    k.OpenProcess.restype = k.OpenThread.restype = k.CreateToolhelp32Snapshot.restype = V; k.OpenProcess.argtypes = k.OpenThread.argtypes = [U, ctypes.c_int, U]; k.CreateToolhelp32Snapshot.argtypes = [U, U]
    for f in ("SuspendThread", "ResumeThread", "CloseHandle"): getattr(k, f).argtypes = [V]
    k.GetThreadContext.argtypes = [V, V]; h = k.OpenProcess(0x1FFFFF, 0, pid)
    if not h: return "OpenProcess %d" % ctypes.get_last_error()
    d.SymSetOptions(0x2 | 0x4); d.SymInitialize.argtypes = [V, ctypes.c_char_p, ctypes.c_int]; d.SymInitialize(h, None, 1)
    d.SymFunctionTableAccess64.restype = V; d.SymFunctionTableAccess64.argtypes = [V, Q]; d.SymGetModuleBase64.restype = Q; d.SymGetModuleBase64.argtypes = [V, Q]; d.SymFromAddr.argtypes = [V, Q, V, V]; ps.GetModuleBaseNameW.argtypes = [V, V, ctypes.c_wchar_p, U]
    d.StackWalk64.argtypes = [U, V, V, V, V, V, V, V, V]
    class TE(ctypes.Structure): _fields_ = [("n", U), ("u", U), ("tid", U), ("pid", U), ("bp", ctypes.c_long), ("dp", ctypes.c_long), ("f", U)]
    s = k.CreateToolhelp32Snapshot(4, 0); e = TE(); e.n = ctypes.sizeof(TE); k.Thread32First.argtypes = k.Thread32Next.argtypes = [V, V]; ids = []; ok = k.Thread32First(s, ctypes.byref(e))
    while ok:
        if e.pid == pid: ids.append(e.tid)
        ok = k.Thread32Next(s, ctypes.byref(e))
    k.CloseHandle(s); R = []
    for tid in ids:
        t = k.OpenThread(0x1FFFFF, 0, tid)
        if not t: R.append((tid, ["OpenThread failed"])); continue
        k.SuspendThread(t); raw = ctypes.create_string_buffer(1232 + 16); at = (ctypes.addressof(raw) + 15) & ~15; ctypes.c_ulong.from_address(at + 0x30).value = 0x10000B; L = []
        if k.GetThreadContext(t, at):
            fr = ctypes.create_string_buffer(512); b = ctypes.addressof(fr)
            for off, reg in ((0, 0xF8), (32, 0xA0), (48, 0x98)): Q.from_address(b + off).value = Q.from_address(at + reg).value; U.from_address(b + off + 12).value = 3
            for _ in range(40):
                if not d.StackWalk64(0x8664, h, t, b, at, None, ctypes.cast(d.SymFunctionTableAccess64, V), ctypes.cast(d.SymGetModuleBase64, V), None): break
                pc = Q.from_address(b).value
                if not pc: break
                si = ctypes.create_string_buffer(88 + 512); U.from_buffer(si, 0).value = 88; U.from_buffer(si, 80).value = 500; dis = Q(0); got = d.SymFromAddr(h, pc, ctypes.byref(dis), si); base = d.SymGetModuleBase64(h, pc); nm = ctypes.create_unicode_buffer(260); base and ps.GetModuleBaseNameW(h, base, nm, 260)
                L.append("%s!%s+0x%x" % (nm.value or "?", ctypes.string_at(ctypes.addressof(si) + 84).decode("latin1") if got else "", dis.value if got else pc - base))
        else: L = ["GetThreadContext %d" % ctypes.get_last_error()]
        k.ResumeThread(t); k.CloseHandle(t); R.append((tid, L))
    d.SymCleanup.argtypes = [V]; d.SymCleanup(h); k.CloseHandle(h); return R


def script(kind, n):
    c = [sys.executable, str(Path(__file__).with_name("hip_exit_hang.py")), "--starts", n] + (["--no-torchvision"] if kind.endswith("notv") else [])
    q = subprocess.run(c, cwd = D, capture_output = True, text = True, encoding = "utf-8", errors = "replace"); x = {"kind": kind, "n": n, "rc": q.returncode, "out": (q.stdout + q.stderr[-1500:])[-5000:]}
    r.setdefault("scripts", []).append(x); print(kind, x["out"], flush = True); save()


def start(kind, n, rest = ()):
    import psutil
    tag = f"{kind}_{n}"; mark, dump, log = D / f"{tag}.mark", D / f"{tag}.stacks", D / f"{tag}.log"; x = {"kind": kind, "n": n}; r["runs"].append(x); t = time.time()
    with open(log, "w", encoding = "utf-8") as f: q = subprocess.Popen([sys.executable, "-c", CHILD, kind, str(mark), str(dump), *rest], cwd = BE, stdout = f, stderr = subprocess.STDOUT, env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", PYTHONIOENCODING = "utf-8"))
    while q.poll() is None and not mark.exists() and time.time() - t < 420: time.sleep(0.1)
    x["work_s"] = round(time.time() - t, 1); t1 = time.time()
    while q.poll() is None and time.time() - t1 < WAIT: time.sleep(0.05)
    x["end_s"] = round(time.time() - t1, 2); x["rc"] = q.poll(); x["mark"] = mark.read_text()[:600] if mark.exists() else None
    if q.poll() is None:
        x["hung"] = True; me = psutil.Process(q.pid); c0 = sum(me.cpu_times()[:2]); time.sleep(3); x["cpu_s_in_3s"] = round(sum(me.cpu_times()[:2]) - c0, 2); x["children"] = [(c.pid, c.name(), " ".join(c.cmdline())[:200]) for c in me.children(recursive = True)]
        x["native"] = []
        for c in [q.pid, *(c[0] for c in x["children"])]:  # the venv's python.exe only starts the real one
            try: v = native(c); x["native"] += [(f"{c}:{t}", l) for t, l in v] if isinstance(v, list) else [(str(c), [v])]
            except Exception as e: x["native"].append((str(c), [repr(e)[:300]]))
        x["python"] = dump.read_text(encoding = "utf-8", errors = "replace")[-5000:]; q.kill(); q.wait(30)
        for c in x["children"]:
            try: psutil.Process(c[0]).kill()
            except Exception: pass
    if kind == "stream_save": x["saved_mib"] = os.path.getsize(str(dump) + ".save") >> 20; os.remove(str(dump) + ".save")
    if kind in ("triton", "triton_import", "compile", "train"): x["said"] = log.read_text(encoding = "utf-8", errors = "replace")[-300:]
    if x["rc"] not in (0, None): x["tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-700:]
    print(tag, {k: v for k, v in x.items() if k not in ("native", "python", "tail", "mark")}, flush = True); save()


try:
    if "train" in a.plan:
        for v, s in (("HF_HOME", ""), ("HF_HUB_CACHE", "/hub"), ("HF_XET_CACHE", "/xet"), ("HF_ASSETS_CACHE", "/assets")): os.environ[v] = str(D) + "/hf" + s
        from huggingface_hub import snapshot_download; snapshot_download("hf-internal-testing/tiny-sdxl-pipe", local_dir = str(D / "tinyxl"))
    for part in a.plan.split(","):
        kind, n, *f = part.split(":")
        if kind.startswith("script"): script(kind, n); continue
        for i in range(int(n)):
            if (time.time() - T0) / 60 > a.lim: r["cut"] = part; break
            start(kind, f"{i}" if not f else f"{f[0][:24]}_{i}", [f"tests/{q}.py" for q in f])
except Exception as e: r["error"] = repr(e)[:500]
r["min"] = round((time.time() - T0) / 60, 1); save()

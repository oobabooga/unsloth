#!/usr/bin/env python3
"""Probe: does a process that used the card end on Windows ROCm? 20 fresh processes per arm and side (both sides are the same code here: 40 in all). First the stack tool shows that it works.
F background pin, then the normal end of Python (a helper process)      P a spawned child (as the VAE kernel builder) that uses the card, also from a second thread, and returns
S background pin, then Studio's own server exit (GPU wait, os._exit)    M the same exit in the middle of the pin
K as F, but ended with TerminateProcess after flushing                  Q as P, ended with Studio's GPU wait and os._exit"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--out", required = True); p.add_argument("--checkout"); p.add_argument("--state"); a, _ = p.parse_known_args()
B = Path(a.checkout) / "studio/backend"; D = Path(a.out).resolve().parent; N = 20; WAIT = 45; WS = Path(__file__).resolve().parent / "winstack.py"
def pipi(x):
    for c in ([sys.executable, "-m", "pip", "install", "-q", x], ["uv", "pip", "install", "-q", "--python", sys.executable, x]):
        try:
            if subprocess.run(c, capture_output = True).returncode == 0: return
        except OSError: pass
if subprocess.run([sys.executable, "-c", "import pytest"]).returncode: pipi("pytest")
pipi("py-spy"); SPY = next((str(x) for x in Path(sys.executable).parent.glob("**/py-spy.exe")), None)
def stack(pid):
    out = subprocess.run([sys.executable, str(WS), str(pid)], capture_output = True, text = True, errors = "replace", timeout = 120); t = out.stdout + out.stderr[-600:]
    if SPY:
        try: q = subprocess.run([SPY, "dump", "--native", "--pid", str(pid)], capture_output = True, text = True, errors = "replace", timeout = 60); t += "\npy-spy: " + q.stdout + q.stderr
        except Exception as e: t += f"\npy-spy: {e!r}"
    return t
q = subprocess.Popen([sys.executable, "-c", "import time; print('up', flush = True); time.sleep(120)"], stdout = subprocess.PIPE, text = True); q.stdout.readline()
kids = subprocess.run(["powershell", "-NoProfile", "-Command", f"Get-CimInstance Win32_Process -Filter 'ParentProcessId={q.pid}' | % ProcessId"], capture_output = True, text = True).stdout.split(); s = stack(int(kids[0]) if kids else q.pid)
subprocess.run(["taskkill", "/F", "/T", "/PID", str(q.pid)], capture_output = True); tool = bool(re.search(r"(?i)python3\d+\+0x", s) and re.search(r"(?i)kernelbase|ntdll", s)); print("STACKTOOL", "works" if tool else "DOES NOT WORK", "py-spy", SPY, "\n" + s[:2500], flush = True)
PIN = """import sys, os, time; sys.path[:0] = ['.', 'tests']
import torch, test_group_offload_background_pin as T, core.inference.diffusion_memory as mem
"""
WHOLE = PIN + "T.test_a_deferred_pin_renders_identically_and_ends_with_every_group_pinned(); print('ENDING', flush = True)\n"
STUDIO = "from utils.gpu_exit_drain import drain_gpu_before_exit as g; g(0); os._exit(0)\n"
MID = PIN + """from diffusers.hooks import apply_group_offloading
net = torch.nn.Sequential(*[torch.nn.Linear(4096, 4096, bias = False, dtype = torch.bfloat16) for _ in range(96)]); class_ = type('P', (), {}); pipe = class_()
top = torch.nn.Module(); top.blocks = torch.nn.ModuleList(net); mem.install_group_pin_wait()
apply_group_offloading(top, onload_device = torch.device('cuda'), offload_device = torch.device('cpu'), offload_type = 'block_level', num_blocks_per_group = 1, use_stream = True, low_cpu_mem_usage = True)
x = torch.randn(64, 4096, dtype = torch.bfloat16, device = 'cuda'); mem._defer_pinning(pipe, top, torch.device('cuda'), None); p = list(getattr(pipe, mem._PENDING_PINS_ATTR)); mem.start_background_pins(pipe)
t = time.time()
while p[0].pinned < (1 << 29) and time.time() - t < 20: time.sleep(.001)
print('ENDING', 'in the middle', p[0]._thread.is_alive(), p[0].pinned >> 20, 'MiB', flush = True)
"""
CHILD = """import multiprocessing as mp, os, sys, threading
def work():
    import torch
    c = torch.nn.Conv2d(64, 64, 3, padding = 1).cuda().half(); x = torch.randn(1, 64, 512, 512, device = 'cuda').half()
    def go():
        with torch.no_grad(): c(x).sum().item()
    t = threading.Thread(target = go); t.start(); t.join(); go(); print('ENDING child', flush = True)
def child(hard):
    sys.path[:0] = ['.']; work()
    if hard:
        from utils.gpu_exit_drain import drain_gpu_before_exit as g; g(0); os._exit(0)
if __name__ == '__main__':
    q = mp.get_context('spawn').Process(target = child, args = (%d,)); q.start(); q.join(); print('child rc', q.exitcode, flush = True)
"""
ARMS = {"F": WHOLE, "P": CHILD % 0, "S": WHOLE + STUDIO, "M": MID + STUDIO, "K": WHOLE + "sys.stderr.flush(); from utils.gpu_exit_drain import _terminate_current_process as z; z(0)\n", "Q": CHILD % 1}
R = {}; stacks = 0
for k, code in ARMS.items(): (D / f"arm_{k}.py").write_text(code, encoding = "utf-8")
for i in range(N):
    for k in ARMS:
        t = time.time(); log = D / f"{a.state}_{k}_{i}.txt"
        with open(log, "w", encoding = "utf-8") as f:
            q = subprocess.Popen([sys.executable, "-X", "utf8", str(D / f"arm_{k}.py")], cwd = B, env = dict(os.environ, PYTHONPATH = str(B)), stdout = f, stderr = subprocess.STDOUT)
            try: rc = q.wait(WAIT)
            except subprocess.TimeoutExpired:
                rc = "STUCK"
                try:
                    pids = [int(x) for x in subprocess.run(["powershell", "-NoProfile", "-Command", f"$a=@({q.pid}); do {{ $n=$a.Count; $a=@($a)+@(Get-CimInstance Win32_Process | ? {{ $a -contains $_.ParentProcessId -and $a -notcontains $_.ProcessId }} | % ProcessId) }} while ($a.Count -gt $n); $a"], capture_output = True, text = True, timeout = 90).stdout.split()]
                    if stacks < 8: stacks += 1; [f.write(f"\n=== STUCK {x}\n{stack(x)}\n") for x in pids]
                except Exception as e: f.write(f"no stack: {e!r}\n")
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(q.pid)], capture_output = True)
        s = log.read_text(encoding = "utf-8", errors = "replace"); m = re.search(r"ENDING.*", s); R.setdefault(k, []).append(rc if m else f"{rc}, no end")
        print("RUN", a.state, k, i, "rc", rc, f"{time.time() - t:.0f} s", m[0] if m else "did not reach the end", flush = True)
        if rc or not m: print(s[-9000:], flush = True)
Path(a.out).write_text(json.dumps({"rc": 0, "done": True, "sum": [f"stack tool {'works' if tool else 'DOES NOT WORK'}"] + [f"{k}: {len(v)} runs, stuck {sum(r == 'STUCK' for r in v)}, other {sum(r not in (0, 'STUCK') for r in v)}" for k, v in R.items()]}, indent = 1), encoding = "utf-8")

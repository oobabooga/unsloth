#!/usr/bin/env python3
"""Probe: does a process that page-locked weights in the background end on Windows? N fresh processes per arm; a stuck one is listed with its threads and native stacks.
T the pin tests; B one background pin, waited for, no pytest; D diffusers' own pinning, no background thread; C a plain use of the card.
Only on the changed side, when T or B got stuck there: the same case again with one change switched off at a time (and all of them). First the three R14c tests."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--out", required = True); p.add_argument("--checkout"); p.add_argument("--state"); a, _ = p.parse_known_args()
B = Path(a.checkout) / "studio/backend"; D = Path(a.out).resolve().parent; N = 12; WAIT = 60
if subprocess.run([sys.executable, "-c", "import pytest"]).returncode: subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, "pytest", "pytest-asyncio"])
if subprocess.run([sys.executable, "-m", "py_spy", "--version"], capture_output = True).returncode: subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, "py-spy"])
END = "import threading, sys; print('ENDING', [(t.name, t.daemon) for t in threading.enumerate()], flush = True)"
HEAD = "import sys, torch; sys.path[:0] = ['.', 'tests']; import test_group_offload_background_pin as T\n"
ARMS = {
    "T": "import sys, pytest; rc = pytest.main(['-q', '-p', 'no:cacheprovider', 'tests/test_group_offload_background_pin.py'])\n" + END + "\nsys.exit(int(rc))",
    "B": HEAD + "T.test_a_deferred_pin_renders_identically_and_ends_with_every_group_pinned()\n" + END,
    "D": HEAD + "x = torch.randn(8, 256, dtype = torch.bfloat16, device = 'cuda'); T._reference(x); torch.cuda.synchronize()\n" + END,
    "C": "import torch; print(torch.randn(8, device = 'cuda').sum().item())\n" + END,
}
def ps(cmd): return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output = True, text = True, errors = "replace", timeout = 90).stdout
R = {}; SUM = []
def once(k, code, tag, off = ()):
        t = time.time(); log = D / f"{a.state}_{tag}.txt"; env = dict(os.environ, **{v: "0" for v in off})
        with open(log, "w", encoding = "utf-8") as f:
            q = subprocess.Popen([sys.executable, "-X", "utf8", "-c", code], cwd = B, env = env, stdout = f, stderr = subprocess.STDOUT)
            try: rc = q.wait(WAIT)
            except subprocess.TimeoutExpired:
                rc = "STUCK"
                try:
                    pids = [int(x) for x in ps(f"$a=@({q.pid}); do {{ $n=$a.Count; $a=@($a)+@(Get-CimInstance Win32_Process | ? {{ $a -contains $_.ParentProcessId -and $a -notcontains $_.ProcessId }} | % ProcessId) }} while ($a.Count -gt $n); $a").split()]
                    f.write(f"\n=== STUCK pids {pids}\n"); f.flush()
                    for pid in pids:
                        f.write(ps(f"Get-Process -Id {pid} | % {{ $_.Name; $_.CPU; $_.Threads | select Id,ThreadState,WaitReason,TotalProcessorTime | ft | out-string }}")); f.flush()
                        s = subprocess.run([sys.executable, "-m", "py_spy", "dump", "--native", "--pid", str(pid)], capture_output = True, text = True, errors = "replace", timeout = 90); f.write(s.stdout + s.stderr); f.flush()
                except Exception as e: f.write(f"no stack: {e!r}\n")
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(q.pid)], capture_output = True)
        s = log.read_text(encoding = "utf-8", errors = "replace"); R.setdefault(k, []).append(rc)
        print("RUN", a.state, tag, "rc", rc, f"{time.time() - t:.0f} s", "reached the end" if "ENDING" in s else "did not reach the end", flush = True)
        if rc: print(s[-7000:], flush = True)
        return rc == "STUCK"
if (B / "tests/test_video_ltx25_te_own_partial.py").exists():
    q = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", "-v", "-p", "no:cacheprovider", "tests/test_video_ltx25_te_own_partial.py"], cwd = B, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 300)
    (D / f"{a.state}_r14c.txt").write_text(q.stdout + q.stderr, encoding = "utf-8"); SUM.append("R14c file: " + (re.findall(r"^=+ (.*(?:passed|failed|error).*) =+$", q.stdout, re.M) or ["no summary"])[-1]); print("R14C", a.state, SUM[-1], "\n".join(l[:300] for l in q.stdout.splitlines() if re.search(r"FAILED|ERROR|te_own_partial.py::", l)), flush = True)
for i in range(N):
    for k, code in ARMS.items(): once(k, code, f"{k}_{i}")
SW = {"L": "UNSLOTH_STUDIO_LEAN_IMPORTS", "H": "UNSLOTH_STUDIO_HUB_REPLAY", "W": "UNSLOTH_DIFFUSION_PLACE_ENCODER_FIRST", "F": "UNSLOTH_LTX25_PIN_BESIDE_WORKER", "R": "UNSLOTH_LTX25_TE_OWN_AFTER_REPLY", "M": "UNSLOTH_STUDIO_MAPPED_RELEASE", "I": "UNSLOTH_DIFFUSION_COMPILE_AFTER_LOAD"}
if a.state != "base":
    k = next((k for k in ("B", "T") if "STUCK" in R[k]), None); t0 = time.time()
    if k:
        # until it gets stuck: 12 clean runs name a change only if the plain arm got stuck clearly more often than 1 in 12
        for name, off in (("all", tuple(SW.values())), *((x, (v,)) for x, v in SW.items())):
            for i in range(N):
                if time.time() - t0 > 40 * 60 or once(f"{k}, without {name}", ARMS[k], f"{k}_without_{name}_{i}", off): break
Path(a.out).write_text(json.dumps({"rc": 0, "done": True, "sum": SUM + [f"{k}: {len(v)} runs, stuck {sum(r == 'STUCK' for r in v)}, other failures {sum(r not in (0, 'STUCK') for r in v)}" for k, v in R.items()]}, indent = 1), encoding = "utf-8")

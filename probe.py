"""A/B the MoE cache's copy of memory-mapped experts (LLAMA_MOE_CACHE_MATERIALIZE) on one host.

Arms (fresh llama-server each): mmap with the copy allowed, mmap with LLAMA_MOE_CACHE_MATERIALIZE=0,
and --load-mode none. Records decode / prompt speed, the mapping and copy log lines, and memory.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

import psutil

GIB = 1024**3
WIN = sys.platform == "win32"

STORY = (
    "Write a long, detailed story about a lighthouse keeper on a remote island who finds a "
    "message in a bottle, and how it changes the next ten years of her life. Describe the island, "
    "the weather, the people she meets and the letters she writes back."
)
PARA = (
    "The history of the printing press is a history of small improvements: better inks, harder "
    "type metal, presses that could be worked faster by fewer people, and paper that could be "
    "made cheaply in large quantities. Each change lowered the cost of a page a little. "
)


def gpu_counters(pid=None):
    if not WIN:
        out = {}
        for card in sorted(os.listdir("/sys/class/drm")):
            base = f"/sys/class/drm/{card}/device"
            for name in ("mem_info_gtt_used", "mem_info_vram_used"):
                p = f"{base}/{name}"
                if re.fullmatch(r"card\d+", card) and os.path.exists(p):
                    try:
                        out[f"{card}_{name}_gib"] = round(int(open(p).read()) / GIB, 3)
                    except OSError:
                        pass
        return out
    paths = [r"\GPU Adapter Memory(*)\Shared Usage", r"\GPU Adapter Memory(*)\Dedicated Usage"]
    if pid:
        paths += [rf"\GPU Process Memory(pid_{pid}_*)\Shared Usage",
                  rf"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage"]
    ps = ("$ErrorActionPreference='SilentlyContinue'; (Get-Counter -Counter @(" +
          ",".join(f"'{p}'" for p in paths) +
          ")).CounterSamples | ForEach-Object { '{0}|{1}' -f $_.Path,$_.CookedValue }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    agg = {}
    for line in r.stdout.splitlines():
        if "|" not in line:
            continue
        path, val = line.rsplit("|", 1)
        try:
            v = float(val)
        except ValueError:
            continue
        kind = ("proc_" if "gpu process memory" in path.lower() else "adapter_") + (
            "shared" if "shared usage" in path.lower() else "dedicated")
        agg[kind + "_gib"] = round(agg.get(kind + "_gib", 0.0) + v / GIB, 3)
    return agg


def win_commit():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {"avail_phys_gib": round(m.ullAvailPhys / GIB, 3),
            "commit_gib": round((m.ullTotalPageFile - m.ullAvailPageFile) / GIB, 3),
            "commit_limit_gib": round(m.ullTotalPageFile / GIB, 3)}


def snapshot(pid=None):
    vm = psutil.virtual_memory()
    d = {"t": round(time.time(), 1), "avail_gib": round(vm.available / GIB, 3),
         "in_use_gib": round((vm.total - vm.available) / GIB, 3), "total_gib": round(vm.total / GIB, 3)}
    if WIN:
        d.update(win_commit())
    else:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            if k in ("Cached", "AnonPages", "Mlocked", "Unevictable", "Shmem"):
                d[k] = round(int(v.split()[0]) * 1024 / GIB, 3)
    d.update(gpu_counters(pid))
    if pid:
        try:
            p = psutil.Process(pid)
            if WIN:
                mi = p.memory_full_info()
                d.update(proc_wset_gib=round(mi.wset / GIB, 3), proc_private_gib=round(mi.private / GIB, 3),
                         proc_peak_wset_gib=round(mi.peak_wset / GIB, 3))
            else:
                for line in open(f"/proc/{pid}/status"):
                    k, v = line.split(":", 1)
                    if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin"):
                        d["proc_" + k] = round(int(v.split()[0]) * 1024 / GIB, 3)
        except Exception as e:  # noqa: BLE001
            d["proc_error"] = str(e)
    return d


def post(port, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(port, proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return False


KEY = re.compile(r"lazy read|buffer size|load_tensors|host_map|materialize|MoE cache|moe.cache|lookups|cannot map|copied|model buffer size|"
                 r"CPU_Mapped|ROCm_Host|ROCm0|offloaded|load_tensors|lazy|failed|error|KV buffer", re.I)


def run_arm(args, name, extra, env_add, port):
    log_path = os.path.join(args.out, f"server-{name}-{port}.log")
    env = dict(os.environ)
    env.pop("LLAMA_MOE_CACHE_MATERIALIZE", None)
    env.update(env_add)
    cmd = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
           "--cpu-moe", "--moe-cache-mib", str(args.cache_mib), "-c", "8192", "-fa", "on", "--parallel", "1",
           *extra, *args.server_args.split()]
    rec = {"arm": name, "cmd": cmd[1:], "env": env_add}
    rec["mem_before"] = snapshot()
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=os.path.dirname(args.server))
        ok = wait_health(port, proc, args.load_timeout)
        rec["load_s"] = round(time.time() - t0, 1)
        rec["healthy"] = ok
        try:
            if ok:
                rec["mem_loaded"] = snapshot(proc.pid)
                post(port, {"prompt": "Hello", "n_predict": 16, "temperature": 0, "cache_prompt": False})
                dec = []
                for i in range(args.reps):
                    r = post(port, {"prompt": STORY, "n_predict": args.n_predict, "temperature": 0, "seed": 1,
                                    "ignore_eos": True, "cache_prompt": False})
                    t = r.get("timings", {})
                    dec.append(round(t.get("predicted_per_second", 0), 2))
                rec["decode_tps"] = dec
                long_prompt = PARA * args.long_reps
                r = post(port, {"prompt": long_prompt, "n_predict": 1, "temperature": 0, "cache_prompt": False})
                t = r.get("timings", {})
                rec["prompt_tokens"] = t.get("prompt_n")
                rec["prompt_tps"] = round(t.get("prompt_per_second", 0), 1)
                rec["mem_after"] = snapshot(proc.pid)
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)
        finally:
            proc.kill()
            try:
                proc.wait(timeout=60)
            except Exception:  # noqa: BLE001
                pass
    time.sleep(5)
    rec["mem_unloaded"] = snapshot()
    lines = open(log_path, encoding="utf-8", errors="replace").read().splitlines()
    rec["log"] = [l[:400] for l in lines if KEY.search(l)][:120]
    rec["exit"] = proc.returncode
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-mib", type=int, default=8192)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--long-reps", type=int, default=60)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--load-timeout", type=int, default=1200)
    ap.add_argument("--arms", default="mmap_copy,mmap_nocopy,none")
    ap.add_argument("--server-args", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    arms = {
        "mmap_copy": (["--load-mode", "mmap"], {}),
        "mmap_nocopy": (["--load-mode", "mmap"], {"LLAMA_MOE_CACHE_MATERIALIZE": "0"}),
        "none": (["--load-mode", "none"], {}),
        "none_lazy_on": (["--load-mode", "none", "--lazy-mode", "on"], {}),
    }
    order = [a for a in args.arms.split(",") if a]
    results = []
    port = 18100
    for rnd in range(args.rounds):
        seq = order if rnd % 2 == 0 else list(reversed(order))
        for name in seq:
            port += 1
            extra, env_add = arms[name]
            rec = run_arm(args, name, extra, env_add, port)
            rec["round"] = rnd
            results.append(rec)
            print(json.dumps({k: rec.get(k) for k in ("arm", "round", "healthy", "load_s", "decode_tps",
                                                         "prompt_tps", "exit", "error")}), flush=True)
            with open(os.path.join(args.out, "results.json"), "w") as f:
                json.dump(results, f, indent=1)
    print("==== SUMMARY ====")
    for rec in results:
        print(f"## {rec['arm']} round {rec['round']} load {rec.get('load_s')} s decode {rec.get('decode_tps')} "
              f"prompt {rec.get('prompt_tps')} ({rec.get('prompt_tokens')} tok)")
        for k in ("mem_before", "mem_loaded", "mem_after", "mem_unloaded"):
            print(f"   {k}: {json.dumps(rec.get(k))}")
        for l in rec.get("log", []):
            print("   | " + l)


if __name__ == "__main__":
    main()

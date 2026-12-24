"""python run_hip.py CORE_DIR OUT_DIR : the Radeon 4-bit kernel and the memory change on this PC, and what Windows refused meanwhile."""
import json, os, shutil, subprocess, sys, time
core, out = map(os.path.abspath, sys.argv[1:3]); os.makedirs(out, exist_ok = True); HERE = os.path.dirname(os.path.abspath(__file__))
def ps(c):
    try: p = subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output = True, text = True, encoding = "utf-8", errors = "replace"); return (p.stdout + p.stderr).strip()
    except OSError as e: return ""
def refused(since):
    return ps("Get-WinEvent -FilterHashtable @{LogName='Microsoft-Windows-CodeIntegrity/Operational'; StartTime=[DateTimeOffset]::FromUnixTimeSeconds(%d).LocalDateTime} -ErrorAction SilentlyContinue | Where-Object { $_.Id -in 3033,3034,3076,3077 } | ForEach-Object { $_.Id.ToString() + ' ' + ($_.Message -replace '\\s+',' ').Substring(0,[Math]::Min(300,($_.Message -replace '\\s+',' ').Length)) }" % int(since)).splitlines()
kept = os.path.join(out, "kernel_cache"); shutil.rmtree(kept, ignore_errors = True); R = {"smart_app_control": ps("(Get-MpComputerStatus).SmartAppControlState"), "runs": {}}
env = {k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_BNB_SHIM", "UNSLOTH_NF4_ROWS"))}; env.update(PYTHONPATH = core, PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8", PYTHONUNBUFFERED = "1", UNSLOTH_NF4_ROWS_CACHE_DIR = kept)
arm = sys.argv[3] if len(sys.argv) > 3 else "win"; new = os.path.exists(os.path.join(core, "unsloth/kernels/nf4_rows_hip.py"))
V = ["arm.py", "vision", arm, None, "model=unsloth/Qwen2-VL-2B-Instruct", "bits=4", "vsteps=24"]; T = ["arm.py", "sft", arm, None, "model=unsloth/Qwen3-1.7B", "bits=4", "steps=15", "save=0"]
jobs = [("hip_first", ["hip_check.py", None], {}), ("hip_from_disk", ["hip_check.py", None], {})] if new else []
for n in range(3): jobs += [(f"vision_{n}", V, {})] + ([(f"vision_no_kernel_{n}", V, {"UNSLOTH_NF4_ROWS_HIP": "0"})] if new else [])
for n in range(2): jobs += [(f"text_{n}", T, {})]
for name, args, extra in jobs:
    t = time.time(); f = os.path.join(out, name + ".json"); log = os.path.join(out, name + ".log")
    with open(log, "w", encoding = "utf-8") as h: rc = subprocess.run([sys.executable, os.path.join(HERE, args[0]), *(f if a is None else a for a in args[1:])], stdout = h, stderr = subprocess.STDOUT, env = {**env, **extra}, cwd = out).returncode
    r = json.load(open(f, encoding = "utf-8")) if os.path.exists(f) else {}; bad = refused(t); R["runs"][name] = {"rc": rc, "sec": round(time.time() - t), "result": r, "refused": bad}
    tail = open(log, encoding = "utf-8", errors = "replace").read(); R["runs"][name]["said"] = [l for l in tail.splitlines() if "4-bit kernel" in l or "Radeon" in l][:5]
    if rc: R["runs"][name]["tail"] = tail[-2500:]
    json.dump(R, open(os.path.join(out, "hip.json"), "w", encoding = "utf-8"), indent = 1, default = str)
    tr = r.get("train") or {}; print(name, "OK" if rc == 0 and r.get("ok") else "FAILED, see " + log, f"{time.time() - t:.0f} s", "| s per step", tr.get("sec_per_step"), "| peak GB", tr.get("peak_gb"), "| kernel runs", r.get("hip_calls"), "| last loss", (tr.get("losses") or [None])[-1], "| refused files", len(bad), flush = True)
shutil.rmtree(os.path.join(out, "work"), ignore_errors = True); print("Smart App Control:", R["smart_app_control"] or "unknown", "| result:", os.path.join(out, "hip.json"))

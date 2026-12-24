"""Strix laptop, Smart App Control ON: does everything run without bitsandbytes and without one refused library of ours?
<studio venv python> strix.py CORE_DIR OUT_DIR   (no switch is set: what a user gets)"""
import json, os, subprocess, sys, time
core, out = map(os.path.abspath, sys.argv[1:3]); os.makedirs(out, exist_ok = True); HERE = os.path.dirname(os.path.abspath(__file__))
def ps(c):
    p = subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output = True, text = True, encoding = "utf-8", errors = "replace"); return (p.stdout + p.stderr).strip()
R = {"smart_app_control": ps("(Get-MpComputerStatus).SmartAppControlState"), "windows": ps("(Get-CimInstance Win32_OperatingSystem).Version"), "runs": {}}
import importlib.metadata as m
R["installed"] = {n: next((d.version for d in m.distributions(name = n)), None) for n in ("bitsandbytes", "torch", "triton-windows", "transformers", "peft", "diffusers", "unsloth")}
def save(): json.dump(R, open(os.path.join(out, "strix.json"), "w", encoding = "utf-8"), indent = 1, default = str)
def refused(since):  # what Windows' code integrity refused since then
    return ps("Get-WinEvent -FilterHashtable @{LogName='Microsoft-Windows-CodeIntegrity/Operational'; StartTime=[DateTimeOffset]::FromUnixTimeSeconds(%d).LocalDateTime} -ErrorAction SilentlyContinue | Where-Object { $_.Id -in 3033,3034,3076,3077 } | ForEach-Object { $_.Id.ToString() + ' ' + ($_.Message -replace '\\s+',' ').Substring(0,[Math]::Min(300,($_.Message -replace '\\s+',' ').Length)) }" % int(since)).splitlines()
env = dict(os.environ, PYTHONPATH = core, WBN_CORE = core, PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8", PYTHONUNBUFFERED = "1")
for k in list(env):
    if k.startswith("UNSLOTH_BNB_SHIM") or k == "UNSLOTH_LOAD_IN_8BIT_AUTO": env.pop(k)
M = "model=unsloth/Qwen3-0.6B"
for id, args in (("4bit", ["sft", "win", M, "bits=4", "steps=15", "save=1"]), ("4bit_uploaded", ["sft", "win", "model=unsloth/Llama-3.2-1B-Instruct-unsloth-bnb-4bit", "steps=10", "save=0"]),
                 ("8bit", ["sft", "win", M, "bits=8", "steps=15", "save=1"]), ("8bit_checkpoint", ["ckpt8", "win", "model=unsloth/Llama-3.2-1B"]), ("lion", ["optim", "win", M, "optim=lion_8bit"]), ("images", ["diffusers", "win"]),
                 # libtriton refused (simulated in the same way in each): everything on plain PyTorch
                 ("16bit_no_triton", ["sft", "win", M, "bits=16", "steps=15", "save=0", "refuse=1"]), ("4bit_no_triton", ["sft", "win", M, "bits=4", "steps=15", "save=0", "refuse=1"]),
                 ("8bit_no_triton", ["sft", "win", M, "bits=8", "steps=15", "save=0", "refuse=1"]), ("lion_no_triton", ["optim", "win", M, "optim=lion_8bit", "refuse=1"])):
    if len(sys.argv) > 3 and id not in sys.argv[3].split(","): continue
    t = time.time(); f = os.path.join(out, id + ".json"); log = os.path.join(out, id + ".log")
    with open(log, "w", encoding = "utf-8") as h: rc = subprocess.run([sys.executable, os.path.join(HERE, "arm.py"), *args[:2], f, *args[2:]], stdout = h, stderr = subprocess.STDOUT, env = env, cwd = out).returncode
    r = json.load(open(f, encoding = "utf-8")) if os.path.exists(f) else {}
    R["runs"][id] = {"rc": rc, "sec": round(time.time() - t), "result": r, "refused": refused(t)}; save()
    print(id, "OK" if rc == 0 and r.get("ok") else "FAILED, see " + log, f"{time.time() - t:.0f} s", "| refused libraries:", len(R["runs"][id]["refused"]), flush = True)
hits = [l for x in R["runs"].values() for l in x["refused"]]
print("bitsandbytes refused:", sum("bitsandbytes" in l.lower() for l in hits), "| other refused:", sorted({l for l in hits if "bitsandbytes" not in l.lower()})[:10]); print("Result:", os.path.join(out, "strix.json"))

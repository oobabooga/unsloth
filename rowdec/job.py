"""Which HIP runtime does a normal Studio start load on this PC, and which total does it report? argv: work dir. No model is downloaded: every load is stopped as soon as the total is known."""
import json, os, secrets, subprocess, sys, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = Path(sys.argv[1]); sys.path.insert(0, str(HERE.parent / "diffusion_bench")); from studio_client import StudioClient
NEW, OLD = "4874b81e24739ab166bf7d278223774f6f331d9a", "26c0f38a813fe626741c4936a3618437a6c96a99"
def src(sha, fix=False):
    d = W / ("s_fix" if fix else "s_" + sha[:7])
    for a in (("init", "-q", str(d)), ("-C", str(d), "config", "core.autocrlf", "false"), ("-C", str(d), "fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", sha), ("-C", str(d), "checkout", "-q", "--detach", "FETCH_HEAD")): subprocess.run(["git", *a], check=True)
    if fix: subprocess.run(["git", "-C", str(d), "apply", str(HERE / "fix.patch")], check=True)
    return d
A, B = src(NEW), src(NEW, True)
CODE = "import {0}\nimport ctypes,sys,torch\nk=ctypes.WinDLL('kernel32');k.GetModuleHandleW.restype=ctypes.c_void_p;k.GetModuleHandleW.argtypes=[ctypes.c_wchar_p];k.GetModuleFileNameW.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_uint32]\nb=ctypes.create_unicode_buffer(600);k.GetModuleFileNameW(k.GetModuleHandleW('amdhip64_7.dll'),b,600);print('P11 bare first={0}',b.value,round(torch.cuda.mem_get_info()[1]/2**30,2))"
for m in ("torch", "triton"):
    p = subprocess.run([sys.executable, "-c", CODE.format(m)], capture_output=True, text=True); print(p.stdout.strip() or f"P11 bare first={m} rc {p.returncode} " + p.stderr[-500:], flush=True)
v = subprocess.run(["powershell", "-c", "(Get-Item C:\\Windows\\System32\\amdhip64_7.dll).VersionInfo | Format-List FileVersion,ProductVersion"], capture_output=True, text=True); print("P11 System32", " ".join(v.stdout.split()) or v.stderr[-300:], flush=True)
for i, (name, tree, wait, kind) in enumerate((("main_video", A, 0, "video"), ("fixed_video", B, 0, "video"), ("fixed_image", B, 0, "images"), ("fixed_page_then_video", B, -1, "video"), ("main_image", A, 0, "images"))):
    home = W / f"p11home{i}"; home.mkdir(); bk = tree / "studio" / "backend"; pw = "Db-" + secrets.token_urlsafe(16); port = 18970 + i; log = W / f"p11_{i}.log"
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}; e.update(P11=name, PYTHONUTF8="1", PYTHONUNBUFFERED="1", UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_STUDIO_PASSWORD=pw, PYTHONPATH=str(bk), HF_HOME=str(W / "p11hf"))
    with open(log, "wb") as f: s = subprocess.Popen([sys.executable, "-u", str(HERE / "server.py"), str(bk / "run.py"), str(port)], cwd=str(home), env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    try:
        for _ in range(200):
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3).read(); break
            except Exception: time.sleep(0.5)
        c = StudioClient(f"http://127.0.0.1:{port}", password=pw); c.login()
        if wait > 0: time.sleep(wait)
        if wait < 0: c.video_gallery(); time.sleep(25)
        c.video_load("unsloth/LTX-2.5-FP8", wait=False) if kind == "video" else c.images_load("unsloth/Krea-2-Turbo", wait=False)
        for _ in range(90):
            time.sleep(1)
            if " TOTAL " in log.read_text(encoding="utf-8", errors="replace"): break
    except Exception as x: print("P11", name, "client", repr(x)[:300], flush=True)
    time.sleep(8); subprocess.run(["taskkill", "/T", "/F", "/PID", str(s.pid)], capture_output=True)
    t = log.read_text(encoding="utf-8", errors="replace").splitlines(); print("\n".join(l[:2600] for l in t if l.startswith("P11") or "auto takes" in l), flush=True)
print("P11 DONE", flush=True)

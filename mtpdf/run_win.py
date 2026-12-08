#!/usr/bin/env python3
"""run_win.py: Windows port of mtpdf/run.sh for the gfx1151 Windows 11 AMD CI boxes (Strix Halo, unified memory).

  python -u run_win.py --work DIR [--backends rocm,vulkan] [--phases on,df]

Public Unsloth prebuilt b13069-mix-eb52623 Windows zips (sha256 = GitHub digest) and public GGUFs (anonymous HF, sha256 = LFS),
listed in files.tsv beside this script. (1) MTP old head vs new head (onrun.py) per backend; (2) DFlash2 draft length vs MTP n2
(sweepdev.py) per backend. Each backend is gated on `llama-server --list-devices` naming its device (ROCm0 / Vulkan0), and every
server log is scanned for the device / offload lines into OUT/engage_<backend>.txt. Writes only under --work. No token is used.
Standard library only."""
import argparse, concurrent.futures as cf, ctypes, glob, hashlib, json, os, platform, re, shutil, subprocess, sys, time, \
    urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mem_info():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    try:
        m = MS(); m.dwLength = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return "phys total %.1f GiB avail %.1f GiB, commit total %.1f GiB avail %.1f GiB" % (
            m.ullTotalPhys / 2**30, m.ullAvailPhys / 2**30, m.ullTotalPageFile / 2**30, m.ullAvailPageFile / 2**30)
    except Exception as e:
        return "mem n/a: %s" % e


def fetch(k, p, sha, dest, work, mdir):
    if k == "gh":
        url = "https://github.com/unslothai/llama.cpp/releases/download/" + p
        f = os.path.join(work, "dl", os.path.basename(p))
    else:
        parts = p.split("/")
        repo, rev, rest = "/".join(parts[:2]), parts[2], "/".join(parts[3:])
        url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, rest)
        f = os.path.join(mdir, dest, os.path.basename(rest))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    last = None
    for attempt in range(8):
        try:
            h = hashlib.sha256(); n = 0; t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "amd-ci-bench/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(f, "wb") as o:
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    o.write(b); h.update(b); n += len(b)
            got = h.hexdigest()
            if got != sha:
                return False, "SHA_BAD %s %s want %s (%d bytes)" % (p, got, sha, n)
            msg = "SHA_OK %s (%.2f GB in %.0f s)" % (p, n / 1e9, time.time() - t0)
            if k == "gh":
                with zipfile.ZipFile(f) as z:
                    z.extractall(os.path.join(work, dest))
                os.remove(f)
            return True, msg
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e)
            time.sleep(10)
    return False, "DL_FAIL %s %s" % (p, last)


def run_cmd(cmd, out_path, env=None, timeout=None):
    with open(out_path, "w", encoding="utf-8", errors="replace") as fo:
        try:
            p = subprocess.run(cmd, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=timeout)
            rc = p.returncode
        except Exception as e:
            fo.write("EXC %s\n" % e); rc = -999
    return rc


def tail(path, n):
    try:
        L = open(path, encoding="utf-8", errors="replace").read().splitlines()
        print("\n".join(L[-n:]), flush=True)
    except Exception as e:
        print("tail n/a", e)


ENG = re.compile(r"(load_tensors:|offload|model buffer size|using device|ggml_vulkan: |ggml_cuda_init|found \d+ ROCm|ROCm\d|Vulkan\d|"
                 r"llama_context:.*buffer size|KV buffer size|system_info|fit|failed|error)", re.I)


def engage(odir, dest):
    """first server log per arm: device / offload lines; plus a CPU-fallback heuristic"""
    L = []
    verdict = {}
    for f in sorted(glob.glob(os.path.join(odir, "**", "srv_*_r0.log"), recursive=True)):
        txt = open(f, encoding="utf-8", errors="replace").read().splitlines()
        hits = [l for l in txt if ENG.search(l)][:60]
        L.append("== %s" % os.path.relpath(f, odir)); L += hits
        dev = [l for l in txt if "model buffer size" in l]
        verdict[os.path.basename(f)] = {"gpu_buffer_lines": [l.strip() for l in dev if "CPU" not in l.split("model buffer")[0]],
                                        "cpu_buffer_lines": [l.strip() for l in dev if "CPU" in l.split("model buffer")[0]],
                                        "offloaded": [l.strip() for l in txt if "offloaded" in l][:2]}
    open(dest, "w", encoding="utf-8").write("\n".join(L) + "\n\n" + json.dumps(verdict, indent=1) + "\n")
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--backends", default="rocm,vulkan")
    ap.add_argument("--phases", default="on,df")
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); M = os.path.join(W, "m")
    for d in (O, M):
        os.makedirs(d, exist_ok=True)
    lf = open(os.path.join(O, "run_win.log"), "a", encoding="utf-8")

    class Tee:
        def __init__(s, *f): s.f = f
        def write(s, x):
            for f in s.f: f.write(x)
        def flush(s):
            for f in s.f: f.flush()
    sys.stdout = Tee(sys.__stdout__, lf)
    py = sys.executable
    du = shutil.disk_usage(W)
    diag = ["runner %s" % os.environ.get("RUNNER_NAME", "?"), "computer %s" % os.environ.get("COMPUTERNAME", "?"),
            platform.platform(), "python %s" % sys.version.split()[0], "cpus %s" % os.cpu_count(), mem_info(),
            "work %s disk total %.0f GB free %.0f GB" % (W, du.total / 1e9, du.free / 1e9)]
    open(os.path.join(O, "diag.txt"), "w", encoding="utf-8").write("\n".join(diag) + "\n")
    print("\n".join(diag), flush=True)
    if du.free < 80e9:
        log("WARNING: under 80 GB free; downloads need about 50 GB")

    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "files.tsv"), encoding="utf-8") if l.strip()]
    want = set(a.backends.split(","))
    rows = [r for r in rows if r[0] == "hf" or r[3].replace("bin_", "") in want]
    t0 = time.time()
    with cf.ThreadPoolExecutor(len(rows)) as ex:
        res = list(ex.map(lambda r: fetch(r[0], r[1], r[2], r[3], W, M), rows))
    msgs = [m for _, m in res] + ["downloads ok=%s in %.0f s" % (all(ok for ok, _ in res), time.time() - t0)]
    open(os.path.join(O, "downloads.txt"), "w", encoding="utf-8").write("\n".join(msgs) + "\n")
    print("\n".join(msgs), flush=True)
    if not all(ok for ok, _ in res):
        log("FATAL: download / sha"); return 2

    sh2 = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    os.makedirs(os.path.join(M, "old"), exist_ok=True)
    try:
        os.link(os.path.join(M, "new", sh2), os.path.join(M, "old", sh2))
    except Exception as e:
        log("hardlink failed (%s), copying shard 2" % e); shutil.copyfile(os.path.join(M, "new", sh2), os.path.join(M, "old", sh2))
    NEW = os.path.join(M, "new", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    OLD = os.path.join(M, "old", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    DQ8 = os.path.join(M, "df", "dflash-Qwen4-35B-A3B-Q8_0.gguf")
    run_cmd([py, "-I", os.path.join(HERE, "detect_mtp_version.py"), NEW, OLD], os.path.join(O, "detect.txt"))
    tail(os.path.join(O, "detect.txt"), 5)

    bins, gate = {}, {}
    for b in [x for x in ("rocm", "vulkan") if x in want]:
        cands = glob.glob(os.path.join(W, "bin_" + b, "**", "llama-server.exe"), recursive=True)
        if not cands:
            log("NO llama-server.exe for", b); gate[b] = "no-binary"; continue
        S = cands[0]; bins[b] = S
        env = dict(os.environ); env["PATH"] = os.path.dirname(S) + os.pathsep + env.get("PATH", "")
        f = os.path.join(O, "bin_%s.txt" % b)
        with open(f, "w", encoding="utf-8") as fo:
            fo.write("binary %s\nfiles %s\n" % (S, sorted(os.listdir(os.path.dirname(S)))))
        for args in (["--version"], ["--list-devices"]):
            g = f + ".part"
            rc = run_cmd([S] + args, g, env=env, timeout=300)
            with open(f, "a", encoding="utf-8") as fo:
                fo.write("$ llama-server %s (rc=%s)\n%s\n" % (" ".join(args), rc, open(g, encoding="utf-8", errors="replace").read()))
            os.remove(g)
        txt = open(f, encoding="utf-8").read()
        dev = re.findall(r"^\s*(ROCm\d+|Vulkan\d+):.*$", txt, re.M)
        gate[b] = "ok" if any(d.lower().startswith(b) for d in dev) else "no-%s-device" % b
        print(txt[-1500:], flush=True)
        log("gate", b, gate[b])
    json.dump(gate, open(os.path.join(O, "gate.json"), "w", encoding="utf-8"))

    status = {}
    for phase in a.phases.split(","):
        for b, S in bins.items():
            if gate[b] != "ok":
                status["%s_%s" % (phase, b)] = "skipped: " + gate[b]; continue
            env = dict(os.environ); env["PATH"] = os.path.dirname(S) + os.pathsep + env.get("PATH", "")
            if phase == "on":
                env["MTPB_NOUT"] = "512"
                cmd = [py, "-u", os.path.join(HERE, "onrun.py"), "--bin", S, "--new", NEW, "--old", OLD,
                       "--out", os.path.join(O, "on_" + b), "--rounds", str(a.rounds)]
            else:
                cmd = [py, "-u", os.path.join(HERE, "sweepdev.py"), "--bin", S, "--model", NEW, "--dq8", DQ8, "--dq4", DQ8,
                       "--out", os.path.join(O, "df_" + b), "--arms", "MTP-n2,DF8-n2,DF8-n3,DF8-n5,DF8-n7,AA-DF8-n3",
                       "--rounds", str(a.rounds)]
            log("=== %s %s" % (phase, b))
            t1 = time.time()
            rc = run_cmd(cmd, os.path.join(O, "%s_%s.log" % (phase, b)), env=env)
            status["%s_%s" % (phase, b)] = "rc=%s in %.0f s" % (rc, time.time() - t1)
            tail(os.path.join(O, "%s_%s.log" % (phase, b)), 16)
            v = engage(os.path.join(O, "%s_%s" % (phase, b)), os.path.join(O, "engage_%s_%s.txt" % (phase, b)))
            for k, x in list(v.items())[:2]:
                log("engage", phase, b, k, json.dumps(x)[:700])
            json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    json.dump({"gate": gate, "status": status}, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(status, indent=1))
    log("=== RUN DONE ===")
    ok = any(os.path.isfile(os.path.join(O, "on_" + b, "p", "rows.jsonl")) for b in bins)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

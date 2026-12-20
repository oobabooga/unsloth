#!/usr/bin/env python3
"""d1m.py --work W --models qwen4,inkling: Windows 11 gfx1151 HIP 'unspecified launch failure' at -c 1048576 (r14.2
b13171-mix-036ab38 ROCm gfx1151 Windows x64 bundle), diagnosis only.

Per model: Studio's Windows Auto argv (captured on these runners from unsloth main, paths rebased), one short /completion per
launch, fresh server each launch. Cases: S1M (repro), S256K (control), bisect of -c between them (32768 granularity), variants at
1M (no --kv-unified, --parallel 1, -fa off, bare = no mmproj / drafter / spec, --no-warmup, LLAMA_QSA_KPOOL_REUSE=0, -ub 256,
GGML_CUDA_DISABLE_GRAPHS=1), then a kernel trace at 1M (AMD_SERIALIZE_KERNEL=3, AMD_SERIALIZE_COPY=3, AMD_LOG_LEVEL=4,
HIP_LAUNCH_BLOCKING=1): the last dispatched kernel before the fault. Plus Windows TDR registry and display driver events.
Public inputs only (GitHub release asset, HF files at pinned revisions); no token.
"""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import i24596 as I  # noqa: E402
import m24612 as M  # noqa: E402

log = I.log
ARGV = {  # Studio Windows Auto argv on these runners (unsloth main 668f285b / cef29fa1), sthip capture; {M} = model folder
    "qwen4": ("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
              "--parallel 4 --flash-attn on --no-context-shift -c 1048576 --video-fps 1 --video-timestamp-interval 2000 -ngl -1 --fit off "
              "--metrics --kv-unified --threads 2 --jinja --verbosity 4 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling "
              "probabilistic --reasoning on --mmproj {M}/mmproj-F16.gguf --ctx-checkpoints 25"),
    "inkling": ("Inkling-2-Mini-UD-Q4_K_XL.gguf",
                "--parallel 4 --flash-attn on --no-context-shift -c 1048576 --ubatch-size 1024 --video-fps 1 --video-timestamp-interval 2000 "
                "-ngl -1 --fit off --metrics --kv-unified --threads 2 --jinja --verbosity 4 --model-draft {M}/dspark-Inkling-2-Mini-Q8_0.gguf "
                "--spec-type draft-dspark --spec-draft-n-max 2 --spec-draft-n-ubatch 64 --mmproj {M}/mmproj-F16.gguf --ctx-checkpoints 10"),
    "nemochonk": ("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
                  "--parallel 4 --flash-attn on --no-context-shift -c 1048576 --video-fps 1 --video-timestamp-interval 2000 -ngl -1 --fit off "
                  "--metrics --kv-unified --threads 2 --jinja --verbosity 4 --model-draft {M}/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf "
                  "--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic --mmproj {M}/mmproj-F16.gguf --ctx-checkpoints 30"),
}
FAULT = re.compile(r"ROCm error|launch failure|Memory access fault|HSA_STATUS|illegal|GGML_ASSERT|out of memory|failed to allocate|hipError")
TRACE_ENV = {"AMD_SERIALIZE_KERNEL": "3", "AMD_SERIALIZE_COPY": "3", "AMD_LOG_LEVEL": "4", "HIP_LAUNCH_BLOCKING": "1"}


def setc(v, c):
    v = list(v); v[v.index("-c") + 1] = str(c); return v


def drop(v, flag, n=1):
    return I.without(v, flag, n)


def bare(v):
    for f in ("--mmproj", "--model-draft", "--spec-type", "--spec-draft-n-max", "--spec-draft-sampling", "--spec-draft-n-ubatch"):
        v = drop(v, f)
    return v


def setopt(v, flag, val):
    v = list(v)
    if flag in v:
        v[v.index(flag) + 1] = val
    else:
        v += [flag, val]
    return v


def post(port, body, timeout):
    req = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def health(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


class Runner:
    def __init__(s, W, O, binhip):
        s.W, s.O, s.bin = W, O, binhip
        s.rows = open(os.path.join(O, "d1m_rows.jsonl"), "a", encoding="utf-8")

    def launch(s, key, name, argv, env_extra=None, trace=False, ready_s=900):
        lf = os.path.join(s.O, "srv", "%s_%s.log" % (key, name)); os.makedirs(os.path.dirname(lf), exist_ok=True)
        env = dict(os.environ); env["PATH"] = os.pathsep.join([s.bin, env.get("PATH", "")])
        env.update(env_extra or {})
        cmd = [os.path.join(s.bin, I.SERVER), "-m", s.main[key], "--host", "127.0.0.1", "--port", str(I.PORT)] + argv
        t0 = time.time()
        fh = open(lf, "w", encoding="utf-8", errors="replace")
        fh.write("[d1m] %s env %s\n" % (" ".join(cmd), json.dumps(env_extra or {}))); fh.flush()
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if I.WIN else 0)
        st, detail, up = "load_fail", "", False
        while time.time() - t0 < ready_s:
            if p.poll() is not None:
                break
            if health(I.PORT):
                up = True; break
            time.sleep(1)
        load_s = round(time.time() - t0, 1)
        if up:
            try:
                r = post(I.PORT, {"prompt": "The capital of France is", "n_predict": 16, "temperature": 0, "cache_prompt": False}, 600)
                txt = (r.get("content") or "")[:80]
                time.sleep(2)
                st = "ok" if p.poll() is None else "died_after_reply"; detail = txt
                if st == "ok":  # a second, longer prompt (4k tokens) exercises more KV rows
                    r = post(I.PORT, {"prompt": "word " * 4000 + "\nSummarize:", "n_predict": 8, "temperature": 0, "cache_prompt": False}, 900)
                    time.sleep(2)
                    st = "ok" if p.poll() is None else "died_after_4k"
            except Exception as e:  # noqa: BLE001
                st = "req_fail"; detail = "%s: %s" % (type(e).__name__, str(e)[:200])
        elif p.poll() is None:
            st = "load_timeout"
        alive = p.poll() is None
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=60) if I.WIN else p.kill()
        except Exception:  # noqa: BLE001
            pass
        try:
            p.wait(60)
        except Exception:  # noqa: BLE001
            pass
        fh.close()
        txt = open(lf, encoding="utf-8", errors="replace").read()
        faults = [ln.strip()[:300] for ln in txt.splitlines() if FAULT.search(ln)][:12]
        info = {k: [ln.strip()[:200] for ln in txt.splitlines() if k in ln][:6] for k in ("KV buffer size", "compute buffer size", "k-pool", "n_ctx_seq")}
        row = {"model": key, "case": name, "status": st, "rc": p.returncode, "alive_at_end": alive, "load_s": load_s,
               "c": argv[argv.index("-c") + 1] if "-c" in argv else None, "env": env_extra or {}, "detail": detail, "faults": faults, "info": info,
               "wall_s": round(time.time() - t0, 1)}
        if trace:
            lines = txt.splitlines()
            sh = [i for i, ln in enumerate(lines) if "ShaderName" in ln or "hipLaunchKernel" in ln or "hipModuleLaunchKernel" in ln or "KernelName" in ln]
            row["trace_lines"] = len(lines); row["trace_kernel_lines"] = len(sh)
            row["last_kernels"] = [lines[i].strip()[:400] for i in sh[-25:]]
            fi = next((i for i, ln in enumerate(lines) if FAULT.search(ln)), None)
            open(lf[:-4] + "_tail.txt", "w", encoding="utf-8").write("\n".join(lines[max(0, (fi or len(lines)) - 1500):(fi or len(lines)) + 200]))
            if os.path.getsize(lf) > 200e6:  # keep the artifact small: head + tail only
                open(lf, "w", encoding="utf-8").write("\n".join(lines[:3000] + ["[d1m] ... cut ..."] + lines[-20000:]))
        s.rows.write(json.dumps(row) + "\n"); s.rows.flush()
        log("CASE", key, name, st, "c=%s" % row["c"], "load %.0fs" % load_s, faults[:2], (row.get("last_kernels") or [])[-3:])
        time.sleep(5)
        return st == "ok"


def win_diag(O):
    if not I.WIN:
        return
    ps = ("Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers' | Format-List | Out-String -Width 300; "
          "Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=(Get-Date).AddHours(-4)} -ErrorAction SilentlyContinue | "
          "Where-Object { $_.ProviderName -match 'Display|amd|Kernel-PnP|WHEA|dxg|LiveKernel' -or $_.Id -eq 4101 } | Select-Object -First 60 "
          "TimeCreated, Id, ProviderName, LevelDisplayName, Message | Format-List | Out-String -Width 300; "
          "Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=(Get-Date).AddHours(-4)} -ErrorAction SilentlyContinue | "
          "Where-Object { $_.Message -match 'llama-server' } | Select-Object -First 20 TimeCreated, Id, ProviderName, Message | Format-List | Out-String -Width 300")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=300, encoding="utf-8", errors="replace")
        open(os.path.join(O, "win_events.txt"), "w", encoding="utf-8").write(r.stdout[-200000:] + r.stderr[-5000:])
    except Exception as e:  # noqa: BLE001
        open(os.path.join(O, "win_events.txt"), "w", encoding="utf-8").write("failed %s" % e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="qwen4")
    ap.add_argument("--budget-min", type=float, default=100)
    ap.add_argument("--no-variants", action="store_true")
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    T0 = time.time()
    keys = a.models.split(",")
    dl = cf.ThreadPoolExecutor(1)
    pend = {keys[0]: dl.submit(M.get_model, W, keys[0])}
    u, sha = I.ASSETS["hip"]
    log(M.fetch_ro(u, os.path.join(W, "dl", os.path.basename(u)), sha))
    b = I.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", "hip"))
    I.probe("hip", b, O)
    win_diag(O)
    R = Runner(W, O, b); R.main = {}
    status = {"tag": I.TAG, "models": keys, "notes": []}
    for i, key in enumerate(keys):
        md = pend.pop(key).result()
        if i + 1 < len(keys):
            pend[keys[i + 1]] = dl.submit(M.get_model, W, keys[i + 1])
        R.main[key] = os.path.join(md, ARGV[key][0])
        base = ARGV[key][1].replace("{M}", md.replace("\\", "/")).split()
        over = lambda: (time.time() - T0) / 60 > a.budget_min  # noqa: E731
        f1 = not R.launch(key, "S1M", base)
        ok256 = R.launch(key, "S256K", setc(base, 262144))
        status["notes"].append("%s S1M %s S256K %s" % (key, "FAIL" if f1 else "ok", "ok" if ok256 else "FAIL"))
        if not f1:
            R.launch(key, "S1M_rep", base); continue
        R.launch(key, "S1M_rep", base)
        # variants first (they localise), trace, then bisect (the threshold)
        if not a.no_variants:
            var = [("nokvu", drop(base, "--kv-unified", 0), None), ("np1", setopt(base, "--parallel", "1"), None),
                   ("bare", bare(base), None), ("nowarm", base + ["--no-warmup"], None), ("kpool0", base, {"LLAMA_QSA_KPOOL_REUSE": "0"}),
                   ("fa_off", setopt(base, "--flash-attn", "off"), None), ("ub256", setopt(setopt(base, "--ubatch-size", "256"), "--batch-size", "256"), None),
                   ("nographs", base, {"GGML_CUDA_DISABLE_GRAPHS": "1"})]
            for nm, v, e in var:
                if over():
                    status["notes"].append("%s budget hit before %s" % (key, nm)); break
                R.launch(key, nm, v, e)
        if not over():
            R.launch(key, "trace_bare", bare(base), TRACE_ENV, trace=True)
            R.launch(key, "trace_S1M", base, TRACE_ENV, trace=True)
        lo, hi = (262144, 1048576) if ok256 else (65536, 262144)
        while hi - lo > 32768 and not over():
            mid = (lo + hi) // 2 // 32768 * 32768
            if R.launch(key, "bis_%d" % mid, setc(base, mid)):
                lo = mid
            else:
                hi = mid
        status["notes"].append("%s bisect: ok at %d, fail at %d" % (key, lo, hi))
        if not over():  # boundary repeat (a single launch can flake)
            R.launch(key, "bis_%d_rep" % lo, setc(base, lo)); R.launch(key, "bis_%d_rep" % hi, setc(base, hi))
            R.launch(key, "bare_bis_%d" % lo, setc(bare(base), lo)); R.launch(key, "bare_bis_%d" % hi, setc(bare(base), hi))
        if i + 1 < len(keys):  # free disk for the next model
            for f in os.listdir(md):
                try:
                    os.remove(os.path.join(md, f))
                except OSError:
                    pass
    win_diag(O)
    status["total_min"] = round((time.time() - T0) / 60, 1)
    json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    log("done", json.dumps(status))


if __name__ == "__main__":
    main()

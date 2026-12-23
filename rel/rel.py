#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""rel.py: release-day check of a PUBLISHED unslothai/llama.cpp package under Studio's real settings, on machines the release gate could not reach (gfx1151 Linux / Windows, RTX 5090 Windows, Mac M5).
Order: 1. both packages from the public release page, sha256 from the release's own list; 2. the new package must report its build number (Studio plans too little context for "build 0" / "build 1");
3. Studio main's own launch plan and switches for each package on THIS machine; 4. gate.py: old, new, new again, 2 rounds, speed, texts, answers, which switches were set and at work.
No token is read or sent. Models are public files at pinned revisions, sha256 checked. Results: WORK/out (REPORT.txt first).

  python -X utf8 -u rel.py --work DIR --new-tag b13559-mix-abcdefg --kind linux-rocm|win-rocm|win-cuda|mac [--gfx gfx1151] [--models q4q4,g26] [--cells d0,d16k,...] [--min-free 60]"""
import argparse, concurrent.futures as cf, glob, json, os, re, shutil, subprocess, sys, urllib.request
import xe
from xe import log
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"
OLD = "b13559-mix-79559e3"   # the release before; --old-tag
NAME = {"linux-rocm": "app-%s-linux-x64-rocm-{gfx}.tar.gz", "win-rocm": "app-%s-windows-x64-rocm-{gfx}.zip", "win-cuda": "app-%s-windows-x64-cuda13-newer.zip", "mac": "llama-%s-bin-macos-arm64.tar.gz"}
SW = ("GGML_ALLOC_NEMO_PAIR GGML_CPU_FA_PACK_K8 GGML_CPU_FA_QUERY_TILES GGML_CPU_FP4_ROWS4 GGML_CPU_Q4K_ROUTE4 GGML_CPU_REPACK_MMID_GEMM GGML_CUDA_KEEPALIVE_PROMPT_PAUSE GGML_CUDA_MMQ_FEW_MULTI GGML_CUDA_MOE_REDUCE_INPLACE "
      "GGML_HIP_CPU_EXPERTS GGML_HIP_HC_PROMPT_FUSE LLAMA_DEV_TOPK_NUCLEUS LLAMA_HIP_PROMPT_DOWN_DMA LLAMA_INKLING_BANDED_CAUSAL_SEQS LLAMA_KV_LEND LLAMA_KV_LEND_CARRY LLAMA_MOE_CACHE_INGRAPH_MAPPED LLAMA_MOE_CPU_MISS "
      "LLAMA_MOE_CPU_MISS_DEV_SHARE LLAMA_MOE_CPU_MISS_PROMOTE_SMALL LLAMA_MOE_CPU_POOL_PROMOTE LLAMA_NEMOCHONK_LM_MIX LLAMA_Q35_ORDER LLAMA_QSA_COMPACT_ALLFIT LLAMA_SERVER_LM_TAIL_MERGE").split()


def shas(tag):
    with urllib.request.urlopen(urllib.request.Request(REL % tag + "llama-prebuilt-sha256.json", headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r:
        return {k: v["sha256"] for k, v in json.load(r)["artifacts"].items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--new-tag", required=True); ap.add_argument("--old-tag", default=OLD); ap.add_argument("--kind", required=True, choices=list(NAME)); ap.add_argument("--gfx", default="gfx1151")
    ap.add_argument("--models", default="q4q4,g26"); ap.add_argument("--cells", default="pp8k,pp32k,pp32k2,d0,d0b,s150,d16k,chat,two,json,tool"); ap.add_argument("--min-free", type=int, default=60, help="GB that must be free on the disk"); ap.add_argument("--only-check", action="store_true", help="package, build number and plan only")
    ap.add_argument("--studio-src", default="", help="an existing unsloth checkout"); ap.add_argument("--dry", default="")
    ap.add_argument("--cuda-dir", default="", help="win-cuda: folder with cudart64_13.dll and cublas64_13.dll; not given: PATH, then the torch of an installed Studio")
    a = ap.parse_args(); xe.DRY = a.dry or None; W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); rep = []; bad = []
    def say(*x): log(*x); rep.append(" ".join(map(str, x))); open(os.path.join(O, "REPORT.txt"), "w", encoding="utf-8").write("\n".join(sorted(rep, key=lambda l: not l.startswith("BUILD NUMBER"))) + "\n")
    free = shutil.disk_usage(W).free / 1e9
    if free < a.min_free and not a.dry: say("STOP: %.0f GB free on the disk, %d needed" % (free, a.min_free)); sys.exit(2)
    xe.load_shas(); models = a.models.split(","); tags = {"r142": a.old_tag, "r15": a.new_tag}; jobs, arc = [], {}
    for b, t in tags.items():
        n = NAME[a.kind].format(gfx=a.gfx) % t; s = {n: ""} if a.dry else shas(t)
        if n not in s: say("STOP: %s has no package %s" % (t, n)); sys.exit(2)
        arc[b] = os.path.join(W, "dl", n); jobs.append((REL % t + n, arc[b], s[n]))
    torch = a.kind.endswith("rocm")   # Studio reads an AMD APU through ROCm torch; NVIDIA through nvidia-smi, a Mac through the system
    with cf.ThreadPoolExecutor(6) as ex:
        fs = [ex.submit(xe.fetch, *j) for j in jobs + ([] if a.only_check else xe.model_jobs(W, models, False)[0])]; cap = ex.submit(xe.capture_python, W, O) if torch else ex.submit(plain_python, W, O)
        for f in fs:
            try: log(f.result())
            except Exception as e: say("STOP: download failed", e); sys.exit(2)
        py = cap.result()[0]
    bins = {b: xe.unpack(arc[b], os.path.join(W, "bins", b)) for b in tags}
    if a.kind == "win-cuda" and not a.dry:
        c = xe.cuda_runtime(a.cuda_dir)
        if not c: say("STOP: no folder with cudart64_13*.dll and cublas64_13*.dll (--cuda-dir, PATH, Studio's torch): the package would run on the CPU"); sys.exit(2)
        os.environ["PATH"] = c + os.pathsep + os.environ.get("PATH", ""); say("CUDA runtime", c)
    for b, d in reversed(list(bins.items())):   # the new package first
        v = xe.probe(b, d, O); m = re.search(r"version:[^\r\n]*\bbuild\s+(\d+)\b", v) or re.search(r"version:\s*(\d+)\b(?!\.)", v); n = int(m.group(1)) if m else None; want = int(re.match(r"b(\d+)", tags[b]).group(1))
        say("%s %s reports build %s, tag says %d: %s" % ("BUILD NUMBER new package" if b == "r15" else "old package", tags[b], n, want, "ok" if n == want else "WRONG"))
        if a.kind == "win-cuda" and not a.dry and not re.search(r"^\s*CUDA\d+:", v, re.M): say("STOP: %s sees no CUDA device, it would run on the CPU" % b); sys.exit(2)
        if n != want: bad.append("%s reports build %s instead of %d" % (b, n, want))
    if bad: say("FAIL:", "; ".join(bad), "- Studio would plan as for an old build; not measured further"); sys.exit(1)
    src = a.studio_src or os.path.join(W, "unsloth")
    if not a.studio_src: subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
    say("Studio", subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI"], capture_output=True, text=True).stdout.strip()); P = {}; nt = threads()
    for m in models:
        mp = os.path.join(W, "m", m, os.path.basename(xe.MODELS[m][0][2])); P["%s@full" % m] = {}
        for b in tags:
            j = os.path.join(O, "sargv", "%s_%s.json" % (m, b)); os.makedirs(os.path.dirname(j), exist_ok=True); e = xe.env_for(bins[b]); e["PYTHONDONTWRITEBYTECODE"] = "1"
            r = subprocess.run([py, "-X", "utf8", os.path.join(xe.HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"), "--fakebin", os.path.join(bins[b], "llama-server" + xe.EXE), "--model", mp, "--ctx", "0", "--spec", "auto",
                                "--label", "%s_%s" % (m, b), "--out-json", j], capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace"); open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
            c = json.load(open(j, encoding="utf-8")) if os.path.exists(j) else {}
            if not c.get("argv"): say("STOP: no Studio plan for", m, b, (r.stdout + r.stderr)[-800:]); sys.exit(2)
            v = xe.clean(c["argv"], ""); v = ["-m", mp] + v + ([] if any(x in ("-t", "--threads") for x in v) or a.kind == "mac" else ["--threads", str(nt)])
            P["%s@full" % m][b] = {"argv": v, "env": {k: x for k, x in (c.get("env_added") or {}).items() if k.startswith(("GGML_", "LLAMA_", "HIP_", "HSA_", "ROC", "AMD_", "GPU_", "CUDA_VISIBLE_DEVICES"))}}
        o, n = P["%s@full" % m]["r142"], P["%s@full" % m]["r15"]; f = lambda v: {v[i]: (v[i + 1] if i + 1 < len(v) and not v[i + 1].startswith("-") else "") for i in range(len(v)) if v[i].startswith("-")}; x, y = f(o["argv"]), f(n["argv"])
        say(m, "launch line changes:", {k: (x.get(k), y.get(k)) for k in {**x, **y} if x.get(k) != y.get(k)} or "none", "| the new package sets", [k for k in SW if k in n["env"] and o["env"].get(k) != n["env"][k]])
    json.dump(P, open(os.path.join(W, "PLANS.json"), "w", encoding="utf-8"), indent=1); shutil.copy(os.path.join(W, "PLANS.json"), O)
    if a.only_check: say("CHECK DONE (nothing measured)"); return
    os.makedirs(os.path.join(W, "box"), exist_ok=True); [shutil.copy(os.path.join(xe.HERE, f), os.path.join(W, "box", f)) for f in ("gate.py", "prompts.json")]
    e = dict(os.environ, GATE_ROOT=W, LEAN_OUT=os.path.join(O, "gate"), GATE_CELLS=a.cells); os.makedirs(e["LEAN_OUT"], exist_ok=True); e.update({"GATE_AMD": "1"} if a.kind == "linux-rocm" else {}); e.update({"GATE_NOVRAM": "1"} if a.kind in ("win-rocm", "mac") else {}); e.update({"GATE_FAKE": "1"} if a.dry else {})
    for m in models:
        with open(os.path.join(O, "gate_%s.log" % m), "wb") as lf: rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(W, "box", "gate.py"), m], env=e, stdout=lf, stderr=subprocess.STDOUT)
        p = os.path.join(e["LEAN_OUT"], m + "_full", "VERDICT.json")
        if not os.path.exists(p): say(m, "NO VERDICT, gate rc", rc, open(os.path.join(O, "gate_%s.log" % m), encoding="utf-8", errors="replace").read()[-1500:]); bad.append(m); continue
        v = json.load(open(p, encoding="utf-8")); say("%s: %s" % (m, "PASS" if v["PASS"] else "FAIL " + "; ".join(v["fail"])[:900])); bad += [] if v["PASS"] else [m]
        for s, c in v["cells"].items(): say("   %-7s old %.1f  new %.1f  ratio %.3f  noise %.3f" % (s, c["r142"], c["r15"], c["ratio"], c["noise"]))
        for s, c in v.get("short", {}).items(): say("   short prompt %-6s first token %.0f -> %.0f ms (noise %.0f), whole reply %.0f -> %.0f ms (noise %.0f)%s" % (s, *c["first_ms"], *c["whole_ms"], "" if c["same_text"] else ", other text"))
        for k in v["set"]: say("   %s=%s: %s" % (k, v["set"][k], v["engaged"].get(k)))
        t = v.get("ties") or []; say("   texts the same: %d of %d; differences (token, gap): %s; lowest free VRAM %s; lowest free RAM and largest private memory of the server (MiB) %s; notes %s" % (sum(x["same"] for x in t), len(t), [(x["at"], x["gap"]) for x in t if not x["same"]], v["vram_free_min"], v.get("ram"), v["noisy"]))
    say("RELEASE CHECK", a.new_tag, "against", a.old_tag); say("RELEASE CHECK", "FAIL: " + ", ".join(bad) if bad else "PASS"); sys.exit(1 if bad else 0)


def plain_python(W, O):
    vd, py = xe.venv(W, "venv_cap"); xe.pip(py, ["-q"] + xe.CAP_DEPS, O, "capdeps"); return py, False


def threads():
    try:
        if xe.WIN: return int(subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"], capture_output=True, text=True, timeout=120).stdout.split()[-1])
        if sys.platform == "darwin": return int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True).stdout)
        t = subprocess.run(["lscpu"], capture_output=True, text=True).stdout; n = int(re.search(r"Core\(s\) per socket:\s+(\d+)", t).group(1)) * int(re.search(r"Socket\(s\):\s+(\d+)", t).group(1)); q = open("/sys/fs/cgroup/cpu.max").read().split()
        return n if q[0] == "max" else max(1, min(n, int(q[0]) // int(q[1])))
    except Exception: return max(1, (os.cpu_count() or 2) // 2)


if __name__ == "__main__":
    main()

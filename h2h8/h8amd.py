#!/usr/bin/env python3
"""h8amd.py: round-8 h2h on one gfx1151 runner (Linux ROCm or Windows HIP). Stdlib only; no token is used or needed.
Fetches the public prebuilts in assets.json (sha256 = GitHub digest) and the public Qwen4-35B-A3B GGUFs (sha256 = LFS), captures
Studio's launch argv plan-only (unsloth main 23177d8, real host detection, the round-8 binary for --help), then runs h8bench.py.

  python -u h8amd.py --work DIR --os linux|windows [--rounds 3]
"""
import argparse, concurrent.futures as cf, hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
MODELS = {
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf": "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
}
STUDIO_REV = "23177d8"
CAP_DEPS = ["fastapi", "pydantic", "structlog", "huggingface_hub>=1.32", "psutil", "gguf", "json5", "jinja2", "httpx", "packaging",
            "typer", "cryptography", "pyjwt", "python-multipart"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, sha):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for _ in range(8):
        try:
            h = hashlib.sha256(); n = 0; t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD %s got %s want %s" % (url, h.hexdigest(), sha); continue
            return "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t0)
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def unpack(arc, dest):
    if arc.endswith(".zip"):
        zipfile.ZipFile(arc).extractall(dest)
    else:
        tarfile.open(arc).extractall(dest)
    return os.path.dirname(next(os.path.join(r, "llama-server" + EXE) for r, _, fs in os.walk(dest) if "llama-server" + EXE in fs))


def benv(d):
    e = dict(os.environ)
    e["PATH"] = d + os.pathsep + e.get("PATH", "")
    if not WIN:
        e["LD_LIBRARY_PATH"] = d + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    return e


def probe(name, d, O):
    out = ""
    for args in (["--version"], ["--list-devices"]):
        r = subprocess.run([os.path.join(d, "llama-server" + EXE)] + args, capture_output=True, text=True, env=benv(d), timeout=300,
                           encoding="utf-8", errors="replace")
        out += "$ %s %s (rc %s)\n%s\n" % (name, " ".join(args), r.returncode, (r.stdout + r.stderr)[-2500:])
    open(os.path.join(O, "version_%s.txt" % name), "w", encoding="utf-8").write(out)
    log(out)
    return out


def capture_python(W, O):
    """A Python that can import Studio's backend for the plan-only capture: venv, else pip --target."""
    vd = os.path.join(W, "venv_cap")
    py = os.path.join(vd, "Scripts" if WIN else "bin", "python" + EXE)
    r = subprocess.run([sys.executable, "-m", "venv", vd], capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(py):
        r = subprocess.run([py, "-m", "pip", "install", "-q"] + CAP_DEPS, capture_output=True, text=True, timeout=1800)
        open(os.path.join(O, "cap_pip.log"), "w", encoding="utf-8").write(r.stdout[-4000:] + r.stderr[-4000:])
        if r.returncode == 0:
            return py, {}
    tgt = os.path.join(W, "pydeps")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", tgt] + CAP_DEPS, capture_output=True, text=True, timeout=1800)
    open(os.path.join(O, "cap_pip_target.log"), "w", encoding="utf-8").write(r.stdout[-4000:] + r.stderr[-4000:])
    return (sys.executable, {"PYTHONPATH": tgt}) if r.returncode == 0 else (None, {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    W = os.path.abspath(a.work); M = os.path.join(W, "m"); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    A = json.load(open(os.path.join(HERE, "assets.json"), encoding="utf-8"))[a.os]  # {a|r|u|uv: [url, sha256]}
    jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in A.values()]
    hf = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/%s/" % REV
    jobs += [(hf + p, os.path.join(M, p.replace("/", os.sep)), s) for p, s in MODELS.items()]
    t0 = time.time()
    with cf.ThreadPoolExecutor(7) as ex:
        for f in [ex.submit(fetch, *j) for j in jobs]:
            log(f.result())
    log("downloads done in %.0f s" % (time.time() - t0))
    q4 = os.path.join(M, "UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    iq4 = os.path.join(M, "UD-IQ4_XS", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
    s2 = iq4.replace("00001-of", "00002-of")
    try:
        os.link(q4.replace("00001-of", "00002-of"), s2)  # byte-identical shard 2
    except Exception:
        shutil.copyfile(q4.replace("00001-of", "00002-of"), s2)
    bins = {}
    for k, (u, s) in A.items():
        bins[k] = unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k))
        probe(k, bins[k], O)
    # upstream: the ROCm/HIP build when it sees the iGPU, else its Vulkan build
    vu = open(os.path.join(O, "version_u.txt"), encoding="utf-8").read()
    if "uv" in bins and not any(t in vu for t in ("ROCm0", "HIP0")):
        log("upstream ROCm/HIP build lists no ROCm device: using upstream Vulkan as u"); bins["u_rocm_unused"] = bins["u"]; bins["u"] = bins["uv"]
    open(os.path.join(O, "upstream_choice.txt"), "w").write("u = %s\n" % bins["u"])
    # Studio capture (plan-only) with the round-8 binary
    caps = {}
    try:
        src = os.path.join(W, "unsloth")
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
        subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO_REV], check=True, timeout=600)
        cl = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %s"], capture_output=True, text=True).stdout.strip()
        log("studio", cl)
        py, extra = capture_python(W, O)
        for g, mp in (("q4", q4), ("iq4", iq4)):
            if not py:
                break
            j = os.path.join(O, "sargv", "st_%s.json" % g); os.makedirs(os.path.dirname(j), exist_ok=True)
            e = benv(bins["a"]); e.update(extra); e["PYTHONDONTWRITEBYTECODE"] = "1"
            r = subprocess.run([py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                "--fakebin", os.path.join(bins["a"], "llama-server" + EXE), "--model", mp, "--ctx", "65536", "--parallel", "1",
                                "--label", "st_" + g, "--out-json", j], capture_output=True, text=True, env=e, timeout=900,
                               encoding="utf-8", errors="replace")
            open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
            plan_line = [x for x in (r.stdout + r.stderr).splitlines() if x.startswith("[plan]")]
            log("capture", g, "rc", r.returncode, plan_line[-1][:3000] if plan_line else (r.stdout + r.stderr)[-1500:])
            if r.returncode == 0 and os.path.exists(j) and json.load(open(j, encoding="utf-8")).get("argv"):
                caps[g] = {"st": j}
    except Exception as e:
        log("studio capture failed:", type(e).__name__, e)
    groups = {"q4": ["a_m0", "a_m0_aa", "a_st", "a_mtp3", "r_m0", "r_st", "u_m0", "u_mtp3"],
              "iq4": ["a_m0", "a_st", "r_m0", "r_st", "u_m0"]}
    cfg = {"ctx": 65536, "rounds": a.rounds, "scens": ["pp8k", "d0", "d16k", "chat", "copy"], "mem": "none" if WIN else "amdgpu",
           "idle_mib": 10 ** 9, "bins": {k: bins[k] for k in ("a", "r", "u")}, "models": {"q4": q4, "iq4": iq4}, "df": "",
           "studio": caps, "groups": groups}
    cp = os.path.join(O, "cfg.json"); json.dump(cfg, open(cp, "w", encoding="utf-8"), indent=1)
    pp = os.path.join(O, "plan.json")
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "h8bench.py"), "plan", cp, pp], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    open(os.path.join(O, "plan.txt"), "w", encoding="utf-8").write(r.stdout + r.stderr); log("plan rc", r.returncode, "\n" + (r.stdout + r.stderr)[-6000:])
    rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")])
    log("h8bench rc", rc)
    for g in groups:
        d = os.path.join(O, "bench", g)
        if os.path.exists(os.path.join(d, "rows.jsonl")):
            r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, "a_st" if "q4" in caps or "iq4" in caps else "a_m0"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            open(os.path.join(O, "summ_%s.md" % g), "w", encoding="utf-8").write(r.stdout + r.stderr); log(g, "\n" + r.stdout)
    print("=== H8AMD DONE ===", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""llama.cpp prebuilt release check on an AMD gfx1151 runner (Linux or Windows), public assets only.

Arms: OLD (old_tag), NEW (new_tag), OLD2 (= OLD binaries again, A/A). Per backend per model:
  text: llama-completion greedy 128 tokens, md5 of stdout, OLD / NEW / OLD2
  speed: llama-bench -p 512 -n 128 -r 3, rounds r0 OLD,NEW,OLD2 / r1 NEW,OLD2,OLD / r2 OLD2,OLD,NEW
Writes only under --work. No token is used (anonymous downloads, sha256 checked).
"""
import argparse, concurrent.futures as cf, hashlib, json, os, re, shutil, statistics, subprocess, sys, tarfile, time, zipfile
from pathlib import Path

PROMPT = ("Explain, step by step, how a bicycle stays upright while moving, and then list three common misconceptions "
          "about it with a short correction for each.")
ORDERS = [["OLD", "NEW", "OLD2"], ["NEW", "OLD2", "OLD"], ["OLD2", "OLD", "NEW"]]
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{int(time.time() - T0)}s]", *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, want, size):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    for attempt in range(3):
        r = subprocess.run(["curl", "-fL", "--retry", "8", "--retry-delay", "10", "-sS", "-o", str(dest), url],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            h = sha256(dest)
            if want is None or h == want:
                return {"file": dest.name, "ok": True, "secs": round(time.time() - t), "sha256": h, "size": size}
            log("SHA_BAD", dest.name, h, "want", want)
        else:
            log("DL_FAIL", dest.name, r.returncode, r.stderr[-300:])
    return {"file": dest.name, "ok": False, "secs": round(time.time() - t)}


def extract(arc, dest):
    dest = Path(dest); dest.mkdir(parents=True, exist_ok=True)
    if str(arc).endswith(".zip"):
        with zipfile.ZipFile(arc) as z:
            z.extractall(dest)
    else:
        subprocess.run(["tar", "xzf", str(arc), "-C", str(dest)], check=True)
    os.remove(arc)


def find_exe(root, name):
    for dp, _, fs in os.walk(root):
        if name + EXE in fs:
            return Path(dp) / (name + EXE)
    return None


def run(cmd, env, timeout, out_txt=None, err_txt=None):
    t = time.time()
    try:
        r = subprocess.run([str(c) for c in cmd], env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
        rc, so, se = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, so, se = "timeout", e.stdout or b"", e.stderr or b""
    if out_txt:
        Path(out_txt).write_bytes(so)
    se_t = se.decode("utf-8", "replace")
    if err_txt:
        Path(err_txt).write_text(se_t, encoding="utf-8")
    return rc, so, se_t, round(time.time() - t, 1)


def placement(stderr):
    keep = []
    for ln in stderr.splitlines():
        if re.search(r"offloaded \d+/\d+ layers|model buffer size|using device|ggml_vulkan: \d|ROCm devices|found \d+ ROCm|"
                     r"Device \d+:|n_cpu_moe|fitting params|tokens per second|load time", ln):
            keep.append(ln.strip()[:200])
    return keep[:30]


def env_for(bindir):
    e = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        e.pop(k, None)
    if WIN:
        e["PATH"] = str(bindir) + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = str(bindir)
    return e


def med(x):
    return statistics.median(x) if x else None


def summarize(rows, cfg, out):
    by = {}
    for r in rows:
        by.setdefault((r["backend"], r["model"]), []).append(r)
    lines = [f"# AMD gfx1151 ({'Windows' if WIN else 'Linux'}) release check: OLD {cfg['old_tag']} vs NEW {cfg['new_tag']}"
             f" (OLD2 = OLD again, A/A)", "",
             "| backend | model | flags extra | text OLD/NEW/OLD2 | test | OLD med | OLD2 med | NEW med | A/A band % | NEW vs OLD % | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    js = []
    for (b, m), rs in by.items():
        tx = {r["arm"]: r for r in rs if r["kind"] == "text"}
        md = {a: (tx[a]["md5"] if a in tx and tx[a]["rc"] == 0 else f"FAIL({tx[a]['rc'] if a in tx else 'none'})")
              for a in ("OLD", "NEW", "OLD2")}
        tstat = ("NEW=OLD" if md["NEW"] == md["OLD"] else "NEW!=OLD") + ", " + ("OLD2=OLD" if md["OLD2"] == md["OLD"] else "OLD2!=OLD")
        if any(str(v).startswith("FAIL") for v in md.values()):
            tstat = "FAIL " + json.dumps(md)
        extra = " ".join(rs[0].get("extra", [])) or "-"
        for test in ("pp512", "tg128"):
            s = {a: [r[test] for r in rs if r["kind"] == "bench" and r["arm"] == a and r.get(test)] for a in ("OLD", "NEW", "OLD2")}
            o, o2, n = med(s["OLD"]), med(s["OLD2"]), med(s["NEW"])
            base = s["OLD"] + s["OLD2"]
            if n is None or not base:
                v, band, d = "NO DATA", None, None
            else:
                bm = med(base)
                band = 100 * (max(base) - min(base)) / bm
                d = 100 * (n / statistics.mean([x for x in (o, o2) if x]) - 1)
                v = "SLOWER" if n < min(base) else "ok"
            f = lambda x: "-" if x is None else f"{x:.2f}"
            lines.append(f"| {b} | {m} | {extra} | {tstat} | {test} | {f(o)} | {f(o2)} | {f(n)} | {f(band)} | "
                         f"{'-' if d is None else f'{d:+.2f}'} | {v} |")
            js.append({"backend": b, "model": m, "extra": extra, "text": md, "text_status": tstat, "test": test,
                       "samples": s, "old_med": o, "old2_med": o2, "new_med": n, "aa_band_pct": band, "delta_pct": d, "verdict": v})
    Path(out, "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(out, "summary.json").write_text(json.dumps(js, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--os", required=True, choices=["linux", "windows"])
    ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=290)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    W = Path(a.work); O = W / "out"; O.mkdir(parents=True, exist_ok=True); M = W / "m"; B = W / "bins"
    rows_f = O / "rows.jsonl"
    rows = []
    backends = cfg["assets"][a.os]
    models = sorted(cfg["models"], key=lambda m: sum(f["size"] for f in m["files"]))
    ex = cf.ThreadPoolExecutor(6)
    bin_futs = {}
    for b, arms in backends.items():
        for tk, ad in arms.items():
            bin_futs[(b, tk)] = ex.submit(lambda ad=ad, b=b, tk=tk: (fetch(ad["url"], W / ad["name"], ad["sha256"], ad["size"]), ad))
    mod_futs = {m["name"]: [ex.submit(fetch, f["url"], M / m["name"] / Path(f["path"]).name, f["sha256"], f["size"])
                            for f in m["files"]] for m in models}
    dl = []
    bins = {}
    for (b, tk), fu in bin_futs.items():
        res, ad = fu.result(); dl.append(res)
        if not res["ok"]:
            log("FATAL asset", ad["name"]); continue
        d = B / f"{tk}_{b}"; extract(W / ad["name"], d)
        comp, bench, srv = find_exe(d, "llama-completion"), find_exe(d, "llama-bench"), find_exe(d, "llama-server")
        if not (comp and bench):
            log("FATAL no llama-completion / llama-bench in", ad["name"]); continue
        bins[(b, tk)] = (comp, bench)
        e = env_for(comp.parent)
        info = []
        for c in ([comp, "--version"], [srv or comp, "--list-devices"]):
            rc, so, se, _ = run(c, e, 120)
            info.append(f"$ {Path(c[0]).name} {c[1]} rc={rc}\n{so.decode('utf-8', 'replace')}{se[-1500:]}")
        Path(O, f"bin_{tk}_{b}.txt").write_text(f"asset {ad['name']} sha256 {ad['sha256']}\n" + "\n".join(info), encoding="utf-8")
        log(f"bin {tk} {b}:", " | ".join(x.strip().splitlines()[-1] if x.strip() else "" for x in info))
    if len(bins) != 2 * len(backends):
        log("FATAL: missing binaries", sorted(bins))
    for m in models:
        res = [f.result() for f in mod_futs[m["name"]]]
        dl += res
        Path(O, "downloads.json").write_text(json.dumps(dl, indent=1), encoding="utf-8")
        if not all(r["ok"] for r in res):
            log("model download failed", m["name"]); continue
        mp = M / m["name"] / Path(m["files"][0]["path"]).name
        for b in backends:
            if (b, "old") not in bins or (b, "new") not in bins:
                continue
            if (time.time() - T0) / 60 > a.budget_min:
                log("BUDGET exhausted; skipping", b, m["name"]); continue
            arm_bin = {"OLD": bins[(b, "old")], "OLD2": bins[(b, "old")], "NEW": bins[(b, "new")]}
            tag = f"{b}_{m['name']}"
            ladder = [[], ["-ncmoe", "16"], ["-ncmoe", "32"], ["-ncmoe", "999"]] if m["moe"] else [[]]
            extra = None
            for arm in ("OLD", "NEW", "OLD2"):
                comp = arm_bin[arm][0]
                tries = ladder if extra is None else [extra]
                for x in tries:
                    cmd = [comp, "-m", mp, "-ngl", "999", "-fa", "on", "-c", "4096", "-n", "128", "--temp", "0", "--seed", "1",
                           "-no-cnv", "--no-display-prompt", "-p", PROMPT] + x
                    rc, so, se, secs = run(cmd, env_for(comp.parent), 1500, O / f"text_{tag}_{arm}.txt", O / f"text_{tag}_{arm}.err")
                    ok = rc == 0 and len(so) > 0
                    r = {"kind": "text", "backend": b, "model": m["name"], "arm": arm, "extra": x, "rc": rc, "secs": secs,
                         "md5": hashlib.md5(so).hexdigest(), "nbytes": len(so), "placement": placement(se),
                         "head": so[:160].decode("utf-8", "replace")}
                    log("text", tag, arm, x, "rc", rc, r["md5"], f"{secs}s")
                    if ok or extra is not None:
                        break
                    log("  stderr tail:", se[-600:].replace("\n", " | "))
                if extra is None:
                    extra = x if ok else []
                r["extra"] = extra
                rows.append(r)
                with open(rows_f, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
            t = {r["arm"]: r for r in rows if r["kind"] == "text" and r["backend"] == b and r["model"] == m["name"]}
            if t["NEW"]["md5"] != t["OLD"]["md5"]:
                a1, a2 = Path(O, f"text_{tag}_OLD.txt").read_bytes(), Path(O, f"text_{tag}_NEW.txt").read_bytes()
                off = next((i for i, (p, q) in enumerate(zip(a1, a2)) if p != q), min(len(a1), len(a2)))
                log("  NEW != OLD text, first differing byte", off)
            for ri in range(a.rounds):
                for arm in ORDERS[ri % 3]:
                    bench = arm_bin[arm][1]
                    cmd = [bench, "-m", mp, "-ngl", "999", "-fa", "1", "-p", "512", "-n", "128", "-r", "3", "-o", "json"] + extra
                    rc, so, se, secs = run(cmd, env_for(bench.parent), 2400, O / f"bench_{tag}_r{ri}_{arm}.json",
                                           O / f"bench_{tag}_r{ri}_{arm}.err")
                    r = {"kind": "bench", "backend": b, "model": m["name"], "arm": arm, "round": ri, "extra": extra, "rc": rc,
                         "secs": secs}
                    try:
                        for e in json.loads(so.decode("utf-8", "replace")):
                            k = "pp512" if e.get("n_gen", 0) == 0 else "tg128"
                            r[k] = e["avg_ts"]; r[k + "_samples"] = e.get("samples_ts")
                            r.setdefault("backends", e.get("backends")); r.setdefault("gpu_info", e.get("gpu_info"))
                            r.setdefault("n_gpu_layers", e.get("n_gpu_layers")); r.setdefault("build", e.get("build_commit"))
                    except Exception as exc:
                        r["parse_error"] = str(exc)[:200]; r["stderr_tail"] = se[-800:]
                    log("bench", tag, f"r{ri}", arm, "rc", rc, "pp", r.get("pp512"), "tg", r.get("tg128"), f"{secs}s")
                    rows.append(r)
                    with open(rows_f, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(r) + "\n")
            summarize(rows, cfg, O)
    summarize(rows, cfg, O)
    print(Path(O, "summary.md").read_text(encoding="utf-8"))
    nb = sum(1 for r in rows if r["kind"] == "bench" and r.get("tg128"))
    log("RUN DONE bench rows with data:", nb)
    sys.exit(0 if nb else 1)


if __name__ == "__main__":
    main()

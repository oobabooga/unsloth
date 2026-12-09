#!/usr/bin/env python3
"""KLD follow-up: OLD vs NEW ROCm text divergence on gfx1151. Public assets only.

Per model, llama-perplexity on wikitext-2 test, -c 512 -b 512, --chunks N, -ngl 999 -fa on:
  base A = ROCm OLD logits; scored: ROCm OLD2 (A/A floor), ROCm NEW, Vulkan OLD, Vulkan NEW
  base B = Vulkan OLD logits; scored: ROCm OLD, ROCm NEW, Vulkan NEW
Equal KLD of ROCm NEW and ROCm OLD against the Vulkan reference = reorder; higher NEW = regression.
"""
import argparse, json, os, re, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relcheck as rc  # noqa: E402

WT = ("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
      "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11")
KEYS = {"ppl": r"Mean PPL\(Q\)\s*:\s*([\d.]+)", "ppl_final": r"Final estimate: PPL = ([\d.]+)",
        "mean_kld": r"Mean\s+KLD:\s*([-\d.eE]+)", "max_kld": r"Maximum KLD:\s*([-\d.eE]+)",
        "p99_kld": r"99\.0%\s+KLD:\s*([-\d.eE]+)", "same_top_p": r"Same top p:\s*([\d.]+)",
        "rms_dp": r"RMS Δp\s*:\s*([\d.]+)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--chunks", type=int, default=20)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    W = Path(a.work); O = W / "out"; O.mkdir(parents=True, exist_ok=True); M = W / "m"; B = W / "bins"; K = W / "kld"; K.mkdir(exist_ok=True)
    ex = rc.cf.ThreadPoolExecutor(6)
    futs = {(b, tk): ex.submit(rc.fetch, ad["url"], W / f"{b}_{ad['name']}", ad["sha256"], ad["size"])
            for b, arms in cfg["assets"]["linux"].items() for tk, ad in arms.items()}
    mf = {m["name"]: [ex.submit(rc.fetch, f["url"], M / m["name"] / Path(f["path"]).name, f["sha256"], f["size"]) for f in m["files"]]
          for m in cfg["models"]}
    wtf = ex.submit(rc.fetch, WT[0], W / "wt.zip", WT[1], None)
    bins = {}
    for (b, tk), fu in futs.items():
        r = fu.result(); ad = cfg["assets"]["linux"][b][tk]
        if not r["ok"]:
            sys.exit(f"asset fail {ad['name']}")
        d = B / f"{tk}_{b}"; rc.extract(W / f"{b}_{ad['name']}", d)
        bins[(b, tk)] = rc.find_exe(d, "llama-perplexity")
        rcode, so, se, _ = rc.run([bins[(b, tk)], "--version"], rc.env_for(bins[(b, tk)].parent), 60)
        rc.log("bin", b, tk, ad["name"], (so.decode() + se).strip().splitlines()[0] if (so or se) else "?")
    if not wtf.result()["ok"]:
        sys.exit("wikitext fail")
    with zipfile.ZipFile(W / "wt.zip") as z:
        (W / "wiki.test.raw").write_bytes(z.read("wikitext-2-raw/wiki.test.raw"))
    res = []
    plan = [("rocm", "old", "base", None), ("rocm", "old", "score", "OLD2 (A/A)"), ("rocm", "new", "score", "NEW"),
            ("vulkan", "old", "score", "vulkan OLD"), ("vulkan", "new", "score", "vulkan NEW")]
    planB = [("vulkan", "old", "base", None), ("rocm", "old", "score", "rocm OLD"), ("rocm", "new", "score", "rocm NEW"),
             ("vulkan", "new", "score", "vulkan NEW")]
    for m in cfg["models"]:
        rs = [f.result() for f in mf[m["name"]]]
        if not all(r["ok"] for r in rs):
            rc.log("model fail", m["name"]); continue
        mp = M / m["name"] / Path(m["files"][0]["path"]).name
        for base_name, steps in (("ref=rocm OLD", plan), ("ref=vulkan OLD", planB)):
            bf = K / f"{m['name']}_{base_name.split('=')[1].replace(' ', '_')}.kld"
            for b, tk, kind, label in steps:
                exe = bins[(b, tk)]
                cmd = [exe, "-m", mp, "-f", W / "wiki.test.raw", "-ngl", "999", "-fa", "on", "-c", "512", "-b", "512",
                       "--chunks", str(a.chunks)]
                cmd += ["--kl-divergence-base", bf] if kind == "base" else ["--kl-divergence-base", bf, "--kl-divergence"]
                tag = f"{m['name']}_{base_name.split('=')[1].replace(' ', '_')}_{kind}_{b}_{tk}"
                code, so, se, secs = rc.run(cmd, rc.env_for(exe.parent), 3600, O / f"ppl_{tag}.out", O / f"ppl_{tag}.err")
                txt = so.decode("utf-8", "replace") + "\n" + se
                r = {"model": m["name"], "ref": base_name, "kind": kind, "backend": b, "build": tk, "label": label, "rc": code, "secs": secs}
                for k, rx in KEYS.items():
                    mm = re.search(rx, txt)
                    if mm:
                        r[k] = float(mm.group(1))
                rc.log(json.dumps(r))
                res.append(r)
                (O / "kld.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
                if kind == "base" and code != 0:
                    break
            try:
                bf.unlink()
            except OSError:
                pass
    lines = ["| model | reference | scored | PPL | mean KLD | 99% KLD | max KLD | same top p % | rc |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        if r["kind"] == "score":
            lines.append(f"| {r['model']} | {r['ref']} | {r['label']} | {r.get('ppl', '-')} | {r.get('mean_kld', '-')} | "
                         f"{r.get('p99_kld', '-')} | {r.get('max_kld', '-')} | {r.get('same_top_p', '-')} | {r['rc']} |")
        else:
            lines.append(f"| {r['model']} | {r['ref']} | (base run) | {r.get('ppl', r.get('ppl_final', '-'))} | | | | | {r['rc']} |")
    (O / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    ok = sum(1 for r in res if r["kind"] == "score" and "mean_kld" in r)
    rc.log("RUN DONE scored rows:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

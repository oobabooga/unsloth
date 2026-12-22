#!/usr/bin/env python3
"""ggml CPU F16 / BF16 matmul with few columns: packed kernel against tinyBLAS. CPU only, base state only."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, traceback, urllib.request
from pathlib import Path
ME = Path(__file__).resolve().parent; SHA = "72205d86252d029d72924f2b59c0d8b1ad8498abadd7b7986c10d41e9af42f9b"
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state}
    if a.state != "base": rec["note"] = "all work is in the base state"; out.write_text(json.dumps(rec)); return 0
    W = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "smallcol"; W.mkdir(parents=True, exist_ok=True)
    try:
        k = W / "cpukit.tgz"; urllib.request.urlretrieve("https://github.com/danielhanchen/sd-cpp-staging/releases/download/win5-test/cpukit.tgz", k); assert hashlib.sha256(k.read_bytes()).hexdigest() == SHA
        tarfile.open(k).extractall(W / "kit", filter="data"); B = next(x for x in (W / "kit").rglob("bin") if x.is_dir()); T = {}
        for lib in ("haswell", "zen4"):
            d = W / lib; shutil.copytree(B, d, symlinks=True); [f.unlink() for f in d.glob("libggml-cpu-*.so") if f.name != f"libggml-cpu-{lib}.so"]; shutil.copy(ME / "colbench", d); os.chmod(d / "colbench", 0o755)
            for nt, reps in ((1, 5), (16, 30)):
                for r in range(4):
                    for arm in ("PT" if r % 2 == 0 else "TP"):
                        o = subprocess.run([str(d / "colbench"), str(nt), str(reps)], cwd=d, env=dict(os.environ, LD_LIBRARY_PATH=str(d), GGML_CPU_F16_PACKED="1" if arm == "P" else "0", **({"GGML_CPU_SGEMM_TYPES": "all"} if arm == "T" else {})), capture_output=True, text=True)
                        if o.returncode: rec["error"] = (o.stdout + o.stderr)[-800:]; out.write_text(json.dumps(rec)); return 0
                        for t, K, M, N, ms, h in re.findall(r"C (\S+) (\d+) (\d+) (\d+) ([0-9.]+) (\w+)", o.stdout): z = T.setdefault(f"{lib} {nt} {t} {K} {M} {N}", {}); z.setdefault(arm, []).append(float(ms)); z.setdefault("bits", []).append(h)
                rec["t"] = T; out.write_text(json.dumps(rec))
        rec["same_bits"] = all(len(set(z["bits"])) == 1 for z in T.values()); [z.pop("bits") for z in T.values()]; rec["sum"] = [str(rec["same_bits"])]
    except Exception: rec["error"] = traceback.format_exc()[-2000:]
    out.write_text(json.dumps(rec)); return 0
sys.exit(main())

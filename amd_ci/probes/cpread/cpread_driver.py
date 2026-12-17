#!/usr/bin/env python3
"""Cold-load A/B driver (stdlib only): FLUX.3 Klein and Krea-2 through Studio's per-component assembler,
main tree vs head tree vs head with UNSLOTH_CUSTOM_PIPELINE_PREAD=0, one fresh process per arm (cpread_arm.py).

Cold reads: Linux evicts the snapshot's pages in the arm itself (POSIX_FADV_DONTNEED per file, Cached before / after
recorded). Windows (--copy): each arm reads a fresh copy made with `robocopy /J` (unbuffered I/O, so the copy's pages
never enter the standby cache), deleted after the arm.

Arms: M main, H head, O head + UNSLOTH_CUSTOM_PIPELINE_PREAD=0; --forced adds MP / HP (UNSLOTH_SAFETENSORS_PREAD=pread
on main / head: the ROCm gate's pressure branch without needing a full host). Rounds rotate the order.

  python cpread_driver.py --py PY --main TREE --head TREE --work DIR --out results.json [--models flux3,krea2]
      [--rounds 2] [--forced] [--copy] [--fetch]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
REPOS = {
    "flux3": ("unsloth/flux-3-image-klein",
              ["modular_model_index.json", "model_index.json", "scheduler/*", "tokenizer/*", "processor/*",
               "text_encoder/*", "transformer/*", "vae/*", "*.json", "*.txt", "*.jinja"],
              ["model.safetensors", "ae.safetensors", "variants/*", "*.png", "*.jpg", "*.md"]),
    "krea2": ("unsloth/Krea-2-Turbo",
              ["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*", "transformer/*", "vae/*"],
              ["turbo.safetensors", "images/*", "*.png", "*.jpg", "*.md"]),
}
ORDERS = (("M", "H", "O"), ("H", "O", "M"), ("O", "M", "H"))


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush = True)


def arm_env(extra: dict) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in TOKEN_VARS and k not in ("UNSLOTH_CUSTOM_PIPELINE_PREAD", "UNSLOTH_SAFETENSORS_PREAD",
                                                "PYTHONPATH")}
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_OFFLINE": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                "UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD": "1"})
    env.update(extra)
    return env


def fetch(py: str, model: str, dest: Path) -> dict:
    repo, allow, ignore = REPOS[model]
    code = ("import sys, json, time\nfrom huggingface_hub import snapshot_download\nt=time.time()\n"
            "for i in range(6):\n    try:\n"
            "        snapshot_download(sys.argv[1], local_dir=sys.argv[2], allow_patterns=json.loads(sys.argv[3]),"
            " ignore_patterns=json.loads(sys.argv[4]), token=False, max_workers=8); break\n"
            "    except Exception as e:\n        print('retry', i, repr(e)[:300], flush=True); time.sleep(20)\n"
            "else:\n    raise SystemExit(3)\nprint('FETCHED', round(time.time()-t,1), flush=True)\n")
    env = arm_env({})
    env.pop("HF_HUB_OFFLINE", None)
    t0 = time.time()
    r = subprocess.run([py, "-c", code, repo, str(dest), json.dumps(allow), json.dumps(ignore)], env = env,
                       capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 10800)
    gib = sum(p.stat().st_size for p in dest.rglob("*.safetensors")) / 2**30 if dest.is_dir() else 0
    res = {"repo": repo, "rc": r.returncode, "seconds": round(time.time() - t0, 1), "gib": round(gib, 2),
           "tail": (r.stdout + r.stderr)[-1200:]}
    log(f"FETCH {model} rc={res['rc']} {res['gib']} GiB in {res['seconds']} s")
    return res


def fresh_copy(src: Path, dst: Path) -> dict:
    shutil.rmtree(dst, ignore_errors = True)
    t0 = time.time()
    r = subprocess.run(["robocopy", str(src), str(dst), "/E", "/J", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/R:1",
                        "/W:1"], capture_output = True, text = True, errors = "replace")
    return {"method": "robocopy /J (unbuffered) fresh copy", "rc": r.returncode, "ok": r.returncode < 8,
            "seconds": round(time.time() - t0, 1)}


def run_arm(py: str, tree: Path, model: str, snap: Path, tag: str, extra: dict, work: Path, a) -> dict:
    out = work / "arms" / f"{model}_{tag}.json"
    out.parent.mkdir(parents = True, exist_ok = True)
    copy = None
    use = snap
    if a.copy:
        use = work / "armcopy" / model
        copy = fresh_copy(snap, use)
        if not copy["ok"]:
            return {"arm": tag, "verdict": "error", "error": f"copy failed {copy}"}
    cmd = [py, "-u", str(HERE / "cpread_arm.py"), "--backend", str(tree / "studio" / "backend"), "--model", model,
           "--snap", str(use), "--arm", tag, "--out", str(out), "--steps", str(a.steps), "--size", str(a.size), "--device", a.device]
    if a.copy:
        cmd.append("--no-evict")
    if tag.startswith("W"):
        cmd.append("--no-render")
    if a.place_cpu:
        cmd.append("--place-cpu")
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd = str(tree / "studio" / "backend"), env = arm_env(extra), capture_output = True,
                           text = True, encoding = "utf-8", errors = "replace", timeout = a.arm_timeout)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-2500:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    try:
        rec = json.loads(out.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"arm": tag, "verdict": "error", "error": f"no record: {exc!r}"[:300]}
    rec.update(rc = rc, wall_s = round(time.time() - t0, 1), log_tail = tail, copy = copy)
    rec.pop("read_files", None)
    if a.copy:
        shutil.rmtree(use, ignore_errors = True)
    log(f"ARM {model} {tag} rc={rc} load_s={rec.get('load_s')} engaged={rec.get('pread_engaged')} "
        f"reads={rec.get('reads')} peak_rss={rec.get('peak_rss_gib')} sha={str(rec.get('image_sha256'))[:12]} "
        f"err={str(rec.get('error'))[:200]}")
    return rec


def summarize(arms: dict) -> dict:
    out = {}
    for model in sorted({r["model"] for r in arms.values() if r.get("model")}):
        rows = {}
        shas = set()
        for tag, r in arms.items():
            if r.get("model") != model or tag.startswith("W"):
                continue
            side = tag.split("_")[0].rstrip("0123456789")
            d = rows.setdefault(side, {"load_s": [], "comp_s": [], "engaged": [], "peak_rss_gib": [], "sha": [],
                                       "ok": []})
            d["ok"].append(r.get("verdict") == "ok")
            if r.get("load_s") is not None:
                d["load_s"].append(r["load_s"])
                d["comp_s"].append(round(sum(c["seconds"] for c in r.get("components") or []), 2))
            d["engaged"].append(r.get("pread_engaged"))
            d["peak_rss_gib"].append(r.get("peak_rss_gib"))
            d["sha"].append(r.get("image_sha256"))
            if r.get("image_sha256"):
                shas.add(r["image_sha256"])
        for d in rows.values():
            if d["load_s"]:
                d["load_median"] = round(statistics.median(d["load_s"]), 2)
                d["comp_median"] = round(statistics.median(d["comp_s"]), 2)
        out[model] = {"arms": rows, "distinct_image_sha": len(shas)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", default = sys.executable)
    ap.add_argument("--main", required = True)
    ap.add_argument("--head", required = True)
    ap.add_argument("--work", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--models", default = "flux3,krea2")
    ap.add_argument("--rounds", type = int, default = 2)
    ap.add_argument("--forced", action = "store_true")
    ap.add_argument("--copy", action = "store_true")
    ap.add_argument("--fetch", action = "store_true")
    ap.add_argument("--snaps", default = None, help = "dir holding <model>/ snapshots (default WORK/snaps)")
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--device", default = "cuda:0")
    ap.add_argument("--place-cpu", action = "store_true")
    ap.add_argument("--size", type = int, default = 512)
    ap.add_argument("--arm-timeout", type = int, default = 3600)
    ap.add_argument("--min-free-gib", type = float, default = 15)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    work = Path(a.work).resolve()
    work.mkdir(parents = True, exist_ok = True)
    snaps = Path(a.snaps).resolve() if a.snaps else work / "snaps"
    trees = {"main": Path(a.main).resolve(), "head": Path(a.head).resolve()}
    sides = {"M": ("main", {}), "H": ("head", {}), "O": ("head", {"UNSLOTH_CUSTOM_PIPELINE_PREAD": "0"}),
             "MP": ("main", {"UNSLOTH_SAFETENSORS_PREAD": "pread"}),
             "HP": ("head", {"UNSLOTH_SAFETENSORS_PREAD": "pread"})}
    res: dict = {"platform": sys.platform, "trees": {k: str(v) for k, v in trees.items()}, "fetch": {}, "arms": {},
                 "skipped": {}, "copy": a.copy, "forced": a.forced}
    outp = Path(a.out)

    def save():
        res["summary"] = summarize(res["arms"])
        outp.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")

    for i, model in enumerate(a.models.split(",")):
        snap = snaps / model
        if a.fetch:
            res["fetch"][model] = fetch(a.py, model, snap)
            save()
            if res["fetch"][model]["rc"] != 0:
                res["skipped"][model] = "fetch failed"
                continue
        if not any(snap.rglob("*.safetensors")):
            res["skipped"][model] = f"no snapshot at {snap}"
            save()
            continue
        gib = sum(p.stat().st_size for p in snap.rglob("*.safetensors")) / 2**30
        free = shutil.disk_usage(work).free / 2**30
        if a.copy and free < gib + a.min_free_gib:
            res["skipped"][model] = f"free {free:.0f} GiB < copy {gib:.0f} + {a.min_free_gib} GiB"
            log(f"SKIP {model}: {res['skipped'][model]}")
            save()
            continue
        if i == 0:
            res["arms"][f"W_{model}"] = run_arm(a.py, trees["head"], model, snap, "W", {}, work, a)
            save()
        for r in range(a.rounds):
            order = list(ORDERS[r % len(ORDERS)])
            if a.forced and r == 0:
                order += ["MP", "HP"]
            for side in order:
                tree, extra = sides[side]
                tag = f"{side}{r + 1}"
                rec = run_arm(a.py, trees[tree], model, snap, tag, extra, work, a)
                rec.update(side = side, round = r + 1)
                res["arms"][f"{tag}_{model}"] = rec
                save()
        if a.fetch and os.environ.get("CPREAD_KEEP_SNAPS") != "1":
            shutil.rmtree(snap, ignore_errors = True)
    save()
    log("SUMMARY " + json.dumps(res["summary"]))
    log("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())

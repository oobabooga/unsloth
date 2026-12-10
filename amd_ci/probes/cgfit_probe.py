#!/usr/bin/env python3
"""Probe: FLUX.2 klein 4B on gfx1151 (unified memory) for one checkout. (1) can this job set a cgroup memory cap
(systemd-run --user --scope MemoryMax, else a writable cgroup v2 child)? (2) uncapped load + 512 px render: pixel sha256.
(3) the same load under a cap below its need: exit code, OOM kill vs UnifiedMemoryShortfallError. Observes only."""
from __future__ import annotations

import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

CAP = os.environ.get("CGFIT_CAP", "4G")


def lines(text: str, tag: str):
    out = []
    for ln in text.splitlines():
        if ln.startswith(tag + " "):
            try:
                out.append(json.loads(ln[len(tag) + 1:]))
            except ValueError:
                pass
    return out


def cgroup_info() -> dict:
    info = {}
    try:
        info["proc_self_cgroup"] = Path("/proc/self/cgroup").read_text().strip()
        rel = next((l[3:] for l in info["proc_self_cgroup"].splitlines() if l.startswith("0::")), None)
        if rel is not None:
            d = Path("/sys/fs/cgroup") / rel.lstrip("/")
            chain = {}
            while True:
                mx = d / "memory.max"
                if mx.exists():
                    chain[str(d)] = mx.read_text().strip()
                if d == Path("/sys/fs/cgroup"):
                    break
                d = d.parent
            info["memory_max_chain"] = chain
        for k in ("MemTotal", "MemAvailable"):
            for l in open("/proc/meminfo"):
                if l.startswith(k + ":"):
                    info[k + "_gib"] = round(int(l.split()[1]) / 2**20, 2)
        for c in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total")):
            info["gtt_total_gib"] = round(int(c.read_text()) / 2**30, 2)
    except Exception as e:  # noqa: BLE001
        info["error"] = repr(e)
    return info


def cap_method(env) -> tuple[list | None, dict]:
    notes = {}
    if shutil.which("systemd-run"):
        r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=64M", "--", "cat", "/proc/self/cgroup"],
                           capture_output = True, text = True, env = env, timeout = 60)
        notes["systemd_run_user"] = {"rc": r.returncode, "out": r.stdout[-300:], "err": r.stderr[-300:]}
        if r.returncode == 0:
            return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={CAP}", "-p", "MemorySwapMax=0", "--"], notes
    else:
        notes["systemd_run"] = "absent"
    # cgroup v2: a child of our own cgroup we can write to (delegated subtree)
    try:
        rel = next(l[3:] for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0::"))
        own = Path("/sys/fs/cgroup") / rel.lstrip("/")
        child = own / "cgfit_cap"
        child.mkdir(exist_ok = True)
        (child / "memory.max").write_text(str(64 << 20))
        notes["cgroup_v2_child"] = str(child)
        return ["CGROUP_V2_CHILD", str(child)], notes
    except Exception as e:  # noqa: BLE001
        notes["cgroup_v2_child_error"] = repr(e)
    return None, notes


def run(cmd, cwd, env, timeout):
    t = time.time()
    try:
        r = subprocess.run(cmd, cwd = cwd, env = env, capture_output = True, text = True, timeout = timeout)
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = "timeout", (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), ""
    return {"rc": rc, "wall_s": round(time.time() - t, 1), "ready": lines(out, "READY"), "result": lines(out, "RESULT"),
            "failed": lines(out, "FAILED"), "stderr_tail": (err or "")[-2500:],
            "shortfall_error_seen": "UnifiedMemoryShortfallError" in (out + err) or "is usable on this device" in (out + err)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    backend = args.checkout / "studio" / "backend"
    worker = str(Path(__file__).resolve().parent / "cgfit_worker.py")
    env = dict(os.environ, PYTHONPATH = str(backend) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop("HF_TOKEN", None)
    obs: dict = {"state": args.state, "cap": CAP, "cgroup": cgroup_info()}
    prefix, notes = cap_method(env)
    obs["cap_method"] = None if prefix is None else prefix[0]
    obs["cap_notes"] = notes
    png = args.out.with_suffix(".png")
    obs["uncapped"] = run([sys.executable, "-u", worker, "--render", "--png", str(png)], backend, env, 5400)
    if prefix is not None:
        if prefix[0] == "CGROUP_V2_CHILD":
            child = Path(prefix[1])
            (child / "memory.max").write_text(str(int(CAP.rstrip("G")) << 30))
            cmd = ["bash", "-c", f'echo $$ > {child}/cgroup.procs && exec "$@"', "_", sys.executable, "-u", worker]
        else:
            cmd = prefix + [sys.executable, "-u", worker]
        obs["capped"] = run(cmd, backend, env, 3600)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

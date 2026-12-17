#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_amd.py (o1 r55 row 7, runs ON the AMD CI gfx1151 Linux runner): bimodal d0 after pp8k, --cache-ram default vs 0.

  python3 -u r7/run_amd.py --work "$AMD_CI_WORK" [--legs hip,vk] [--rounds 4]

Binaries: round-13b candidate (unslothai/llama.cpp run 49962384873, tag b13171-mix-e627525, unpublished) linux-x64-rocm-gfx1151 and
linux-x64-vulkan, shipped in the branch under r7/assets (split under the 95 MB branch file cap, re-joined here, sha256 checked).
Model: unsloth/Qwen4-35B-A3B-GGUF UD-IQ3_XXS @ 3260a77d (anonymous HF, sha256 = LFS) = the fleet3 cell that showed A/A d0 0.52x.
Argv: the fleet3 Studio Auto argv for that cell (outputs/h2h_fleet3_amd/amdci/summary.md:133), --cache-ram swapped per arm.
Arms per leg (rotated per round, fresh server each): def (--cache-ram 40108), zero (--cache-ram 0), aa (= def), gap (= def + 15 s
idle between the pp8k and the first post d0). Output: OUT/<leg>/rows.jsonl, srv logs, dev_*.tsv (sysfs sclk / busy / power / GTT),
OUT/<leg>/summary.md (summ7.py), OUT/result.json.
No token, secret or credential is used or sent."""
import argparse, hashlib, json, os, subprocess, sys, tarfile, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
ASSETS = {"hip": ("app-b13171-mix-e627525-linux-x64-rocm-gfx1151.tar.gz", "487f909b210a2c00574fcb9e1a4c593d0d7d6840d4b469ef5b36822835005d18"),
          "vk": ("app-b13171-mix-e627525-linux-x64-vulkan.tar.gz", "e09251d642d71a7a32dc0ff3c24c3548d75134f6dd327d2446e45292e727e10d")}
Q4 = "unsloth/Qwen4-35B-A3B-GGUF"; Q4R = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
MODEL = [(Q4, Q4R, "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30"),
         (Q4, Q4R, "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")]
STUDIO = ("--parallel 4 --flash-attn on --no-context-shift -c 1048576 --video-fps 1 --video-timestamp-interval 2000 -ngl -1 --fit off "
          "--metrics --kv-unified --jinja --verbosity 4 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic "
          "--reasoning on --chat-template-kwargs {\"preserve_thinking\":true} --ctx-checkpoints 25").split()
ARMS = "def=--cache-ram;40108,zero=--cache-ram;0,aa=--cache-ram;40108,gap=--cache-ram;40108;@GAP"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, want):
    if os.path.exists(dest) and sha(dest) == want:
        return "SHA_OK cached %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True); last = ""
    for _ in range(4):
        try:
            rq = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(rq, timeout=120) as r, open(dest + ".tmp", "wb") as o:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    o.write(b)
            got = sha(dest + ".tmp")
            if got == want:
                os.replace(dest + ".tmp", dest); return "SHA_OK %s %s" % (os.path.basename(dest), want[:12])
            last = "SHA_BAD got %s" % got
        except Exception as e:
            last = repr(e)[:200]; time.sleep(10)
    raise SystemExit("DL_FAIL %s %s" % (url, last))


def asset(leg, work):
    name, want = ASSETS[leg]; d = os.path.join(HERE, "assets"); f = os.path.join(d, name)
    if not os.path.exists(f):
        parts = sorted(x for x in os.listdir(d) if x.startswith(name + ".part"))
        with open(f, "wb") as o:
            for p in parts:
                o.write(open(os.path.join(d, p), "rb").read())
    got = sha(f)
    if got != want:
        raise SystemExit("ASSET SHA_BAD %s %s" % (name, got))
    dest = os.path.join(work, "bins", leg); os.makedirs(dest, exist_ok=True)
    t = tarfile.open(f)
    t.extractall(dest, filter="tar") if hasattr(tarfile, "data_filter") else t.extractall(dest)
    b = os.path.dirname(next(os.path.join(r, "llama-server") for r, _, fs in os.walk(dest) if "llama-server" in fs))
    return b, "SHA_OK %s" % name


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--legs", default="hip,vk")
    ap.add_argument("--rounds", type=int, default=6); x = ap.parse_args()
    out = os.path.join(x.work, "out"); os.makedirs(out, exist_ok=True); res = {"legs": {}, "notes": []}
    mdir = os.path.join(x.work, "m", "q4iq3")
    for repo, rev, path, want in MODEL:
        res["notes"].append(fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path), os.path.join(mdir, os.path.basename(path)), want))
        log(res["notes"][-1])
    m = os.path.join(mdir, os.path.basename(MODEL[0][2]))
    for leg in x.legs.split(","):
        b, note = asset(leg, x.work); res["notes"].append(note)
        v = subprocess.run([b + "/llama-server", "--version"], capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=b))
        dv = subprocess.run([b + "/llama-server", "--list-devices"], capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=b))
        res["legs"][leg] = {"version": (v.stdout + v.stderr).strip().splitlines()[-1:], "devices": [l for l in (dv.stdout + dv.stderr).splitlines() if "0:" in l]}
        log(leg, res["legs"][leg])
        lo = os.path.join(out, leg)
        cmd = [sys.executable, "-u", os.path.join(HERE, "seq7.py"), "--bin", b, "--out", lo, "--rounds", str(x.rounds), "--port", "18431",
               "--d0-tokens", "192", "--pp-file", os.path.join(HERE, "p16k.txt"), "--pp-chars", "33000", "--gap", "15", "--arms", ARMS,
               "--", "-m", m] + STUDIO
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0")
        r = subprocess.run(cmd, env=env); res["legs"][leg]["seq_rc"] = r.returncode
        s = subprocess.run([sys.executable, os.path.join(HERE, "summ7.py"), lo], capture_output=True, text=True)
        open(os.path.join(lo, "summary.md"), "w").write(s.stdout + s.stderr)
        res["legs"][leg]["verdict"] = [l for l in s.stdout.splitlines() if l.startswith("VERDICT")]
        log(leg, res["legs"][leg]["verdict"])
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

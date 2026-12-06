#!/usr/bin/env python3
"""prep.py WORK: download the public test models (resume until the size matches), write WORK/vars.txt."""
import os
import sys
import time
import urllib.request
import shutil

MODELS = {
    "QWEN06": ("unsloth/Qwen3-0.6B-GGUF", "50968a4468ef4233ed78cd7c3de230dd1d61a56b", "Qwen3-0.6B-BF16.gguf", 1198182848),
    "LLAMA1B": ("unsloth/Llama-3.2-1B-Instruct-GGUF", "b69aef112e9f895e6f98d7ae0949f72ff09aa401", "Llama-3.2-1B-Instruct-F16.gguf", 2479595168),
}


def fetch(url, dest, want):
    for attempt in range(12):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if have == want:
            return "ok"
        if have > want:
            os.remove(dest)
            have = 0
        req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:
                    have = 0
                with open(dest, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 16 << 20)
        except Exception as ex:  # noqa: BLE001
            print("retry %s: %r" % (os.path.basename(dest), ex), flush=True)
        time.sleep(min(60, 5 * (attempt + 1)))
    return "ok" if os.path.exists(dest) and os.path.getsize(dest) == want else "FAILED"


def main():
    w = sys.argv[1]
    md = os.path.join(w, "models")
    os.makedirs(md, exist_ok=True)
    lines = ["W=" + w]
    bad = 0
    for k, (repo, rev, fn, size) in MODELS.items():
        dest = os.path.join(md, fn)
        st = fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, fn), dest, size)
        print("model %s %s" % (fn, st), flush=True)
        bad += st != "ok"
        lines.append("%s=%s" % (k, dest))
    with open(os.path.join(w, "vars.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

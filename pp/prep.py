#!/usr/bin/env python3
"""prep.py WORK [KEY,KEY,...]: download the public test models (resume until the size matches), write WORK/vars.txt."""
import os
import sys
import time
import urllib.request
import shutil
import concurrent.futures as cf

MODELS = {
    "QWEN06": ("unsloth/Qwen3-0.6B-GGUF", "50968a4468ef4233ed78cd7c3de230dd1d61a56b", [("Qwen3-0.6B-BF16.gguf", 1198182848)]),
    "LLAMA1B": ("unsloth/Llama-3.2-1B-Instruct-GGUF", "b69aef112e9f895e6f98d7ae0949f72ff09aa401", [("Llama-3.2-1B-Instruct-F16.gguf", 2479595168)]),
    "INK2MINI": ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", [("Inkling-2-Mini-UD-Q2_K_XL.gguf", 9138716608)]),
    "Q38": ("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", [("Qwen3.8-27B-UD-IQ2_XXS.gguf", 7206043648)]),
    "Q4": ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c", [("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", 11876524128),
                                                                                      ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", 11520258240)]),
    "FLASH": ("unsloth/Qwen3.8-Flash-Next-GGUF", "f5d175de2cf7f720d45d6064019a81fcf056e986", [("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf", 10946618),
                                                                                           ("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf", 37568095648),
                                                                                           ("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf", 28800138432)]),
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
    keys = sys.argv[2].split(",") if len(sys.argv) > 2 else list(MODELS)
    jobs = []
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        for k in keys:
            repo, rev, files = MODELS[k]
            for fn, size in files:
                dest = os.path.join(md, os.path.basename(fn))
                jobs.append((fn, ex.submit(fetch, "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, fn), dest, size)))
            lines.append("%s=%s" % (k, os.path.join(md, os.path.basename(files[0][0]))))
        for fn, fut in jobs:
            st = fut.result()
            print("model %s %s" % (fn, st), flush=True)
            bad += st != "ok"
    with open(os.path.join(w, "vars.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

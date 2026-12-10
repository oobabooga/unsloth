#!/usr/bin/env python3
"""Run test-backend-ops FLASH_ATTN_EXT on Vulkan0 with the FA flip shader on (default) and off
(GGML_VK_DISABLE_FA_FLIP=1); count FAIL lines; VKFLIP_ENGAGED (diagnostic print in this build) shows the flip ran."""
import json, os, platform, subprocess, sys, time

W = sys.argv[1]
OUT = os.path.join(W, "out")
EXE = ".exe" if platform.system() == "Windows" else ""
bins = json.load(open(os.path.join(W, "bins.json"), encoding="utf-8"))
tbo = os.path.join(bins["base"], "test-backend-ops" + EXE)
lines = []
CFG = {"default": {}, "noflip": {"GGML_VK_DISABLE_FA_FLIP": "1"}, "forceflip": {"GGML_VK_FORCE_FA_FLIP": "1"}}
for name in (sys.argv[2] if len(sys.argv) > 2 else "default,noflip").split(","):
    extra = CFG[name]
    env = dict(os.environ); env.update(extra)
    t = time.time()
    p = subprocess.run([tbo, "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, errors="replace", env=env, timeout=7200)
    txt = p.stdout
    open(os.path.join(OUT, "ops_%s.txt" % name), "w", encoding="utf-8").write(txt)
    fails = [l.strip() for l in txt.splitlines() if "FAIL" in l and "FLASH_ATTN_EXT" in l]
    open(os.path.join(OUT, "fails_%s.txt" % name), "w", encoding="utf-8").write("\n".join(fails) + "\n")
    summ = [l.strip() for l in txt.splitlines() if "tests passed" in l]
    dev = [l.strip() for l in txt.splitlines() if l.startswith("ggml_vulkan: 0 =")][:1]
    line = "OPS %s rc=%d %.0fs fails=%d engaged=%s %s %s" % (name, p.returncode, time.time() - t, len(fails), "VKFLIP_ENGAGED" in txt,
                                                          " | ".join(summ), " ".join(dev))
    print(line, flush=True); lines.append(line)
open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

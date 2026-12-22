#!/usr/bin/env python3
"""pin #754 with the shader on by default (on.patch): GGML_VK_FA_DIRECT_512 unset = on, 0 = off, 1 = on. Op tests of head 512 and one 2,048-token prompt of Gemma-4-26B with each setting; the log line of the shader is the check. No timing."""
import argparse, os, re, sys, threading, traceback
import vks as V
import fa
import vk376 as K


def env(d, on):
    e = fa.env(d, on or "0")
    if on is None:
        e.pop(K.SW)
    return e


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); rows, void = [], fa.ST["void"]; R = []
    rp, rev, fs = fa.HF["g26"]; f, sha, n = fs["q4"]; m = os.path.join(W, "m", f); th = threading.Thread(target=lambda: R.append(V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (rp, rev, f), m, sha, n))); th.start()
    try:
        d = K.build(W, "on.patch"); th.join()
        if not R or not R[0][0]:
            void.append("download %s" % R)
        if d:
            for name, on in (("unset", None), ("0", "0"), ("1", "1")):
                rc, t = fa.cap([V.tool(d, "test-backend-ops"), "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT", "-p", "hsk=512"], "ops_%s.log" % name, env(d, on)); ran = K.MARK in t; g = (re.findall(r"(\d+)/(\d+) tests passed", t) or [("0", "1")])[-1]
                rows.append("| head 512 op tests | %s | %s | %s/%s |" % (name, "yes" if ran else "no", *g)); V.log(rows[-1])
                if rc or ran != (name != "0") or g[0] != g[1]:
                    void.append("ops %s rc %s ran %s %s" % (name, rc, ran, g))
                if R and R[0][0]:
                    rc, t = fa.cap([V.tool(d, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-p", "2048", "-n", "0", "-r", "1", "-v"], "marker_%s.log" % name, env(d, on), 3600); ran = K.MARK in t; rows.append("| Gemma-4-26B, 2,048 tokens | %s | %s | exit %s |" % (name, "yes" if ran else "no", rc)); V.log(rows[-1])
                    if rc or ran != (name != "0"):
                        void.append("model %s rc %s ran %s" % (name, rc, ran))
    except Exception:  # noqa: BLE001
        void.append(traceback.format_exc()[-1500:])
    t = "\n".join(["# Pin 754, on by default, Windows gfx1151 Vulkan", "void: %s" % void, "", "| check | GGML_VK_FA_DIRECT_512 | direct shader ran | result |", "|---|---|---|---|"] + rows); open(os.path.join(V.OUT, "SUMMARY.md"), "w").write(t + "\n"); print(t, flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())

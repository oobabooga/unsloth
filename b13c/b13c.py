#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""b13c.py (o1 r65, QUEUE row 13c rerun): AMD CI gfx1151 driver for o1 r58 58-apu-ubatch-ladder v2 (Studio-only change).

Why a rerun: bundle 4 (12-17) was VOID because Studio's switch did not change argv on Windows Vulkan. Root cause: Studio's
Vulkan inventory gives every iGPU total 0 (llama_cpp.py _get_gpu_free_memory_vulkan), so Strix Halo is always in
_shared_gpu_ids and the r58 gate (`on & shared -> False`) refused the APU it targets. v2 admits a total-0 Vulkan device when the
Vulkan probe names a large AMD APU (_VULKAN_LARGE_APU_NAME_RE, the signal Studio already adopts the iGPU by).

No llama.cpp build: the change is Studio-only, so the arms run the round-13 candidate release binaries b13171-mix-e627525 (the
same binaries as bundle 4, so its forced-ub1024 numbers stay comparable). Studio = public unsloth at STUDIO_SHA (+ v2 patch for
the off / on captures, unpatched for main). Reuses bundle 4's helpers (b4.py, f3amd.py, h8bench.py).

Step 0 (fail fast): plan-only captures main / off / on. ENGAGEMENT GATE: main == off byte-identical, on adds --ubatch-size
(1024 on Windows Vulkan at 1M: KQ-mask cap; 1024 or 2048 on Linux HIP), every other on-vs-off difference is --cache-ram, and the
Studio log of the on capture has "admitted by UNSLOTH_RESIDENT_UBATCH_VK_UMA=1". Gate miss -> VOID_NO_ENGAGEMENT, exit 3, no timing.
Then arms off / on (Studio's own on argv) / off_aa, rotated by h8bench x R rounds, pp512 / pp8k / d16k (TTFT + decode) / d0 / chat;
the server log's n_ubatch per launch is the runtime engagement line. Then llama-perplexity KLD ub512 base vs ub1024 (and ub2048 when
the on plan took it) with ub256 as the re-split control. b13csumm.py writes VERDICT.md.

  python -u b13c.py --work W --os windows --art-vk b13c/app-b13171-mix-e627525-windows-x64-vulkan.zip [--rounds 5] [--budget-min 55]
  python -u b13c.py --work W --os linux [--rounds 5] [--budget-min 55]          (release HIP bundle re-joined from b13c/assets)
"""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import b4 as B4  # noqa: E402  (bundle 4 helpers: capture / mk_arm / run_group / kld / join_parts / unpack_art)
import f3amd as F  # noqa: E402

STUDIO_SHA = "56273682849c84409897ba60fcd0023f2a92eb27"
PATCH = "58-apu-ubatch-ladder.v2.studio.patch"
SW = "UNSLOTH_RESIDENT_UBATCH_VK_UMA"
ENGAGE = "admitted by UNSLOTH_RESIDENT_UBATCH_VK_UMA=1"
SCENS = ["pp512", "pp8k", "d0", "d16k", "chat"]
log = F.log


def opt_val(argv, flag):
    return argv[argv.index(flag) + 1] if argv and flag in argv and argv.index(flag) + 1 < len(argv) else None


def strip_pairs(argv, flags):
    out, skip = [], False
    for x in argv or []:
        if skip:
            skip = False; continue
        if x in flags:
            skip = True; continue
        out.append(x)
    return out


def gate(O, clean, caps, fam):
    """Engagement gate on the plan-only captures; returns (ok, detail)."""
    main, off, on = clean.get(fam + "_main"), clean.get(fam + "_off"), clean.get(fam + "_on")
    d = {"main_eq_off": main is not None and main == off}
    if off is None or on is None:
        d["why"] = "missing capture"; return False, d
    d["off_ub"], d["on_ub"] = opt_val(off, "--ubatch-size"), opt_val(on, "--ubatch-size")
    d["off_ctx"], d["on_ctx"] = opt_val(off, "-c"), opt_val(on, "-c")
    d["off_np"], d["on_np"] = opt_val(off, "--parallel"), opt_val(on, "--parallel")
    d["cache_ram"] = [opt_val(off, "--cache-ram"), opt_val(on, "--cache-ram")]
    rest_eq = strip_pairs(off, {"--ubatch-size", "--batch-size", "--cache-ram"}) == strip_pairs(on, {"--ubatch-size", "--batch-size", "--cache-ram"})
    d["only_ub_differs"] = rest_eq
    lg = os.path.join(O, "sargv", fam + "_on.log")
    txt = open(lg, encoding="utf-8", errors="replace").read() if os.path.exists(lg) else ""
    d["studio_lines"] = [x.split("] ", 1)[-1][:240] for x in txt.splitlines() if "Qwen4 on GPU" in x][-4:]
    d["engage_line"] = ENGAGE in txt
    ok = bool(d["main_eq_off"] and d["on_ub"] in ("1024", "2048") and d["off_ub"] in (None, "512") and d["on_ctx"] == d["off_ctx"]
              and d["on_np"] == d["off_np"] and rest_eq and d["engage_line"])
    if not ok:
        d["why"] = "on argv did not engage as planned (see fields)"
    return ok, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--os", required=True, choices=("linux", "windows"))
    ap.add_argument("--art-vk", default=""); ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--budget-min", type=float, default=60)
    a = ap.parse_args()
    B4.T0 = time.time()
    F.load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    st = {"os": a.os, "row": "13c", "studio_sha": STUDIO_SHA, "notes": [], "groups": {}}
    sp = os.path.join(O, "b4_status.json")  # b4summ.py reads this name
    save = lambda: json.dump(st, open(sp, "w", encoding="utf-8"), indent=1)  # noqa: E731
    mj, links = F.model_jobs(W, ["q4q4"], False)
    with cf.ThreadPoolExecutor(8) as ex:
        fs = [ex.submit(F.fetch, *j) for j in mj] + [ex.submit(F.fetch, B4.WIKI[0], os.path.join(W, "dl", "wikitext-2-raw-v1.zip"), B4.WIKI[1])]
        capf = ex.submit(F.capture_python, W, O)
        for f in fs:
            try:
                log(f.result())
            except Exception as e:
                log("FETCH FAILED", e); st["notes"].append("fetch failed: %s" % e)
        cap_py, cap_gpu = capf.result()
    for s_, d in links:
        os.makedirs(os.path.dirname(d), exist_ok=True); F.link(s_, d)
    zipfile.ZipFile(os.path.join(W, "dl", "wikitext-2-raw-v1.zip")).extractall(os.path.join(W, "wiki"))
    md = os.path.join(W, "m", "q4q4"); M = os.path.join(md, os.path.basename(F.MODELS["q4q4"][0][2]))
    files = [M, os.path.join(md, F.MODELS["q4q4"][1][1])]
    st["torch_gpu"] = cap_gpu; log("setup done in %.0f s" % (time.time() - B4.T0))
    # ---- release binaries (no build)
    fam = "hip" if a.os == "linux" else "vk"
    try:
        if fam == "hip":
            binp = F.unpack(B4.join_parts(W), os.path.join(W, "bins", "rel_hip"))
        else:
            binp = B4.unpack_art(W, a.art_vk, "vk")
    except Exception as e:
        st["notes"].append("bins: %s" % e); save(); log("bins failed", e); print("=== B13C DONE ===", flush=True); return 1
    out = F.probe(fam, binp, O)
    if not F.has_gpu(out, vk=(fam == "vk")):
        st["notes"].append("%s lists no GPU device" % fam); st["verdict_hint"] = "HARNESS"; save(); print("=== B13C DONE ===", flush=True); return 1
    st["bins"] = [fam]; save()
    # ---- step 0: Studio plan captures + engagement gate (fail fast)
    caps = {}
    try:
        src = os.path.join(W, "unsloth"); srcm = os.path.join(W, "unsloth_main")
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
        if subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO_SHA], timeout=900).returncode != 0:
            subprocess.run(["git", "-C", src, "fetch", "-q", "origin", STUDIO_SHA], check=True, timeout=900)
            subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO_SHA], check=True, timeout=900)
        subprocess.run(["git", "-C", src, "worktree", "add", "-q", "--detach", srcm, STUDIO_SHA], check=True, timeout=900)
        r = subprocess.run(["git", "-C", src, "apply", os.path.join(HERE, PATCH)], capture_output=True, text=True)
        st["studio_patch_rc"] = r.returncode; log("studio patch rc", r.returncode, r.stderr[-500:])
        if r.returncode != 0:
            raise RuntimeError("v2 patch did not apply at %s" % STUDIO_SHA)
        be, bem = os.path.join(src, "studio", "backend"), os.path.join(srcm, "studio", "backend")
        sb = os.path.join(binp, "llama-server" + B4.EXE)
        for lab, b_, envs in ((fam + "_main", bem, []), (fam + "_off", be, []), (fam + "_on", be, [SW + "=1"])):
            caps[lab] = B4.capture(cap_py, b_, sb, M, lab, O, envs)
    except Exception as e:
        log("studio capture failed", type(e).__name__, e); st["notes"].append("studio capture failed: %s" % e)
    clean = {k: F.clean(v["argv"], md) if v.get("argv") else None for k, v in caps.items()}
    json.dump(clean, open(os.path.join(O, "STUDIO_argv.json"), "w", encoding="utf-8"), indent=1)
    ok, gd = gate(O, clean, caps, fam)
    st["gate"] = gd; st["gate_ok"] = ok; save()
    log("ENGAGEMENT GATE", "PASS" if ok else "FAIL", json.dumps(gd)[:1500])
    if not ok:
        st["verdict_hint"] = "VOID_NO_ENGAGEMENT"; save()
        subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "b13csumm.py"), O])
        print("=== B13C DONE ===", flush=True); return 3
    # ---- timing: off / on / off_aa (Studio's own argv), rotated
    se = B4.senv_of(caps[fam + "_off"]); se_on = B4.senv_of(caps[fam + "_on"])
    off, on = clean[fam + "_off"], clean[fam + "_on"]
    arms = [B4.mk_arm("off", binp, off, M, files, se), B4.mk_arm("on", binp, on, M, files, se_on), B4.mk_arm("off_aa", binp, off, M, files, se)]
    g = B4.run_group(O, fam, arms, a.rounds, SCENS, a.budget_min, 95.0)
    st["groups"][fam] = g; save()
    ubs = sorted({1024, int(gd["on_ub"])}) + [256]
    st["groups"]["kld_" + fam] = B4.kld(O, binp, M, ubs, a.budget_min, fam); save()
    st["wall_s"] = round(time.time() - B4.T0); save()
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "b4summ.py"), O], capture_output=True, text=True, encoding="utf-8", errors="replace")
    open(os.path.join(O, "SUMMARY.md"), "w", encoding="utf-8").write(r.stdout + r.stderr)
    subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "b13csumm.py"), O])
    print("=== B13C DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

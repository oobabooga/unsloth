#!/usr/bin/env python3
"""p3amd.py: phase 3 (round-29 g14 patches) on one gfx1151 runner. Stdlib only, no token. Same shape as p14amd.py (phase 2, fixed harness).
Binaries built in this run's build job from wt_final2 49261c276534 + patches, each patch behind its own default-off env switch:
  HIP (Linux only): + 29-hip-fa-wmma-512 (GGML_HIP_FA_WMMA_512) + 29-hip-gdn-mma-rdna (GGML_HIP_GDN_MMA_RDNA), overlaid on the round-10 bundle
  Vulkan:           + 29-vk-iq3-xxs-mmq (GGML_VK_IQ3_XXS_MMQ), standalone (system Vulkan loader + driver)
Per patch: test-backend-ops (none / switch=1), KLD (switch 0 base, switch 1 vs base, switch 0 A/A vs base), qbench arms P0 / P1 / P0_aa rotated,
fresh server per launch, greedy text identity. Server argv: Studio's batch defaults (-ub 512, f16 KV), -lm none, -lv 4, spec off.

  python -u p3amd.py --work DIR --os linux|windows [--hip-art PATH] --vk-art PATH [--rounds 3] [--skip tbo,proof,kld] [--only fa512,gdn,vkiq3]
"""
import argparse, collections, glob, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f3amd as F  # noqa: E402

WIN = os.name == "nt"; EXE = ".exe" if WIN else ""
SWS = ["GGML_HIP_FA_WMMA_512", "GGML_HIP_GDN_MMA_RDNA", "GGML_VK_IQ3_XXS_MMQ", "GGML_HIP_BANDED_WMMA", "GGML_VK_TOP_K_ROWS"]
KVW = "Flash Attention over K/V rows"  # resolve_fused_ops warning when the backend lacks the rows path
SRV = ["-np", "1", "-fa", "on", "-ngl", "99", "-c", "40960", "-b", "2048", "-ub", "512", "--jinja", "-lm", "none", "-lv", "4"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def env_with(B, extra=None, vk=False):
    e = dict(os.environ)
    if WIN:
        e["PATH"] = B + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = B + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    for k in SWS:
        e.pop(k, None)
    if vk:  # keep the HIP runtime out of the Vulkan process: one device, Vulkan0
        e["HIP_VISIBLE_DEVICES"] = ""
    e.update(extra or {})
    return e


def run(cmd, out, env, timeout):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, stdout=open(out, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=env, timeout=timeout)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    return rc, time.time() - t0


def grep(path, *keys):
    try:
        return [ln.rstrip() for ln in open(path, encoding="utf-8", errors="replace") if any(k in ln for k in keys)]
    except Exception:
        return []


# kernel-level engagement proof (one short pp512 per arm, switch off / on)
FAM = {"fa512": {"mma512": r"flash_attn_ext_f16(?:ILi|<\s*)512\D", "tile512": r"flash_attn_tile(?:ILi|<\s*)512\D"},
       "gdn": {"gdn_mma": r"gdn_single", "gdn_scalar": r"gated_delta_net_cuda"},
       "vkiq3": {"iq3xxs_q8_1": r"iq3_xxs_q8_1", "iq3xxs_other": r"iq3_xxs(?!_q8_1)", "iq3s_q8_1": r"iq3_s_q8_1"},
       "banded": {"banded_wmma_amd": r"flash_attn_ext_banded_wmma_amd", "banded_f32": r"flash_attn_ext_banded_f32", "banded_vec": r"flash_attn_ext_banded_vec",
                  "banded_mma": r"flash_attn_ext_banded_mma(?!_tile)"},
       "vktopk": {"top_k_rows": r"top_k_rows", "top_k_mask": r"top_k_mask", "fa_any": r"flash_attn"}}
VKF = {"vkiq3": "iq3", "vktopk": ""}  # GGML_VK_PIPELINE_STATS filter ("" lists every compiled pipeline)
PCTX = {"vktopk": ["-c", "32768", "-b", "2048", "-ub", "512"]}  # QSA top-k only selects rows on a long context
NEED = {"fa512": ("mma512", "tile512"), "gdn": ("gdn_mma", "gdn_scalar"), "vkiq3": ("iq3xxs_q8_1", None), "banded": ("banded_wmma_amd", "banded_f32"), "vktopk": ("top_k_rows", None)}


def find_rocprof():
    c = [shutil.which("rocprofv3")] + sorted(glob.glob("/opt/rocm*/bin/rocprofv3"))
    return next((x for x in c if x and os.path.exists(x)), None)


def kernel_proof(pn, B, sw, km, O, vk):
    import re
    ppl = os.path.join(B, "llama-perplexity" + EXE)
    base = [ppl, "-m", km, "-f", os.path.join(HERE, "kld.txt"), ] + PCTX.get(pn, ["-c", "512", "-b", "512", "-ub", "512"]) + ["--chunks", "1", "-ngl", "99", "-fa", "on", "-lm", "none"]
    out = {"method": None}
    rp = None if vk else find_rocprof()
    for arm, v in (("off", None), ("on", "1")):
        e = env_with(B, {sw: v} if v else {}, vk)
        lf = os.path.join(O, "proof_%s_%s.log" % (pn, arm))
        names = collections.Counter()
        if vk:
            out["method"] = "GGML_VK_PIPELINE_STATS=%r (pipelines are compiled lazily on first use, so a listed pipeline was used) + GGML_VK_PERF_LOGGER=1" % VKF[pn]
            e.update({"GGML_VK_PIPELINE_STATS": VKF[pn] or "_", "GGML_VK_PERF_LOGGER": "1"})
            rc, _ = run(base, lf, e, 1800)
            for ln in grep(lf, "pipeline stats for"):
                names[ln.split("pipeline stats for", 1)[1].strip().rstrip(":")] += 1
            perf = [ln for ln in grep(lf, "iq3_xxs", "TOP_K", "FLASH_ATTN", "CUSTOM") if "MUL_MAT" in ln or "TOP_K" in ln or "FLASH_ATTN" in ln or "CUSTOM" in ln][:60]
        elif rp:
            out["method"] = "rocprofv3 --kernel-trace --stats (%s)" % rp
            d = os.path.join(O, "rocprof_%s_%s" % (pn, arm)); shutil.rmtree(d, ignore_errors=True)
            rc, _ = run([rp, "--kernel-trace", "--stats", "--output-format", "csv", "-d", d, "-o", "run", "--"] + base, lf, e, 1800)
            for f in glob.glob(os.path.join(d, "**", "*kernel_stats.csv"), recursive=True):
                import csv
                for row in csv.DictReader(open(f, encoding="utf-8", errors="replace")):
                    names[row.get("Name", "")] += int(row.get("Calls", "1") or 1)
            perf = []
            if not names:
                out["rocprof_failed_%s" % arm] = "rc=%s, no kernel_stats rows; fell back to AMD_LOG_LEVEL=3" % rc
        if not vk and not names:
            out["method"] = (out["method"] or "") + ("; " if rp else "rocprofv3 not on the runner; ") + "HIP runtime AMD_LOG_LEVEL=3 'ShaderName' dispatch lines"
            e.update({"AMD_LOG_LEVEL": "3"})
            rc, _ = run(base, lf, e, 1800)
            for ln in open(lf, encoding="utf-8", errors="replace"):
                if "ShaderName" in ln:
                    names[ln.split("ShaderName", 1)[1].strip(" :\n")] += 1
            # keep the evidence, drop the bulk
            keep = [ln for ln in open(lf, encoding="utf-8", errors="replace") if "ShaderName" not in ln and ":3:" not in ln][-300:]
            open(lf + ".kernels.txt", "w", encoding="utf-8").write("".join("%7d %s\n" % (c, n) for n, c in names.most_common()))
            open(lf, "w", encoding="utf-8").write("".join(keep))
            perf = []
        fam = {k: sum(c for n, c in names.items() if re.search(rx, n)) for k, rx in FAM[pn].items()}
        out[arm] = {"kv_rows_warning": [x[:240] for x in grep(lf, KVW)][:4],
                    "rc": rc, "families": fam, "n_kernel_names": len(names),
                    "examples": {k: [n[:200] for n in names if re.search(rx, n)][:3] for k, rx in FAM[pn].items()}, "perf_iq3": perf}
    new, old = NEED[pn]
    on, off = out["on"]["families"], out["off"]["families"]
    out["engaged"] = bool(on.get(new)) and not off.get(new)
    out["replaced_old"] = None if old is None else (bool(off.get(old)) and on.get(old, 0) < off.get(old, 0))
    if not out["on"]["n_kernel_names"]:
        out["engaged"] = None  # no kernel names captured at all: unproven, not disproven
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--os", required=True)
    ap.add_argument("--hip-art", default=""); ap.add_argument("--vk-art", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dry", default=""); ap.add_argument("--skip", default=""); ap.add_argument("--only", default="")
    ap.add_argument("--phase", type=int, default=3)
    a = ap.parse_args()
    F.DRY = a.dry or None
    F.load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    hip = bool(a.hip_art)
    res = {"os": a.os, "notes": ["GGML_HIP_GDN_MMA_RDNA threshold is hard-coded (RDNA3.5: n_tokens >= 512); no env knob, so no 256/1024 sweep. "
                                 "At -ub 512 a 1024 threshold would never engage and 256 differs only on sub-512 tail ubatches."]}
    models = (["q4iq3"] + (["q4q4", "g26"] if hip else [])) if a.phase == 3 else (["q4q4", "q4iq3"] + (["ink"] if hip else []))
    jobs = []
    if hip:
        u, s = F.ASSETS[a.os]["r10"]
        jobs.append((u, os.path.join(W, "dl", os.path.basename(u)), s))
    mj, links = F.model_jobs(W, models, False)
    mj = [j for j in mj if not any(x in os.path.basename(j[1]) for x in ("dflash", "dspark", "mtp-"))]
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(6) as ex:
        for f in [ex.submit(F.fetch, *j) for j in jobs + mj]:
            log(f.result())
    for s_, d in links:
        if os.path.exists(s_):
            os.makedirs(os.path.dirname(d), exist_ok=True); F.link(s_, d)
    bins = {}
    if hip:
        r10 = F.unpack(jobs[0][1], os.path.join(W, "bins", "r10"))
        bins["hip"] = F.overlay_r11(W, O, r10, a.hip_art)
        shutil.move(os.path.join(O, "r11_overlay.txt"), os.path.join(O, "p3_hip_overlay.txt"))
    if os.path.isdir(a.vk_art):
        bins["vk"] = a.vk_art
    elif os.path.exists(a.vk_art):
        bins["vk"] = F.unpack(a.vk_art, os.path.join(W, "bins", "vk"))
    for k, B in bins.items():
        for args in (["--version"], ["--list-devices"]):
            r = subprocess.run([os.path.join(B, "llama-server" + EXE)] + args, capture_output=True, text=True, env=env_with(B, vk=k == "vk"), timeout=300,
                               encoding="utf-8", errors="replace")
            log("$ %s llama-server" % k, *args, "\n" + (r.stdout + r.stderr)[-1500:]); res["%s_%s" % (k, args[0][2:])] = (r.stdout + r.stderr)[-600:]
    m = lambda d, f: os.path.join(W, "m", d, f)  # noqa: E731
    Q4 = m("q4q4", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    IQ3 = m("q4iq3", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf")
    G26 = m("g26", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
    INK = m("ink", "Inkling-2-Mini-UD-Q4_K_XL.gguf")
    # patch: (switch, binary, backend device, tbo [(op, params regex)], KLD model, timing [(tag, model, scens)])
    P = {"fa512": ("GGML_HIP_FA_WMMA_512", "hip", "ROCm0", [("FLASH_ATTN_EXT", "")], G26, [("g26", G26, ["pp8k", "d16k", "chat"])]),
         "gdn": ("GGML_HIP_GDN_MMA_RDNA", "hip", "ROCm0", [("GATED_DELTA_NET", "")], Q4, [("q4q4", Q4, ["pp8k"]), ("q4iq3", IQ3, ["pp8k"])]),
         "vkiq3": ("GGML_VK_IQ3_XXS_MMQ", "vk", "Vulkan0", [("MUL_MAT", "type_a=iq3"), ("MUL_MAT_ID", "type_a=iq3")], IQ3, [("q4iq3", IQ3, ["pp8k", "d0"])])}
    P4 = {"banded": ("GGML_HIP_BANDED_WMMA", "hip", "ROCm0", [("FLASH_ATTN_EXT", "")], INK, [("ink", INK, ["pp8k", "d0", "d16k"])]),
          "vktopk": ("GGML_VK_TOP_K_ROWS", "vk", "Vulkan0", [("FLASH_ATTN_EXT", "")], Q4, [("q4q4", Q4, ["d16k", "d32k"]), ("q4iq3", IQ3, ["d16k", "d32k"])])}
    KCTX = {"vktopk": "32768"}
    if a.phase == 4:
        P = P4
        res["notes"] = ["phase 4: wt_final2 + 30-hip-fattn-banded-wmma (GGML_HIP_BANDED_WMMA) / 30-vk-top-k-rows-qsa (GGML_VK_TOP_K_ROWS)"]
    only = [x for x in a.only.split(",") if x] or list(P)
    res["tbo"], res["kld"], res["timing"] = {}, {}, {}
    for pn in only:
        sw, bk, dev, ops, km, tims = P[pn]
        if bk not in bins:
            res["notes"].append("%s: no %s binary on this OS/run, skipped" % (pn, bk)); continue
        B = bins[bk]; vk = bk == "vk"
        # 1. test-backend-ops: switch off / on
        tbo = os.path.join(B, "test-backend-ops" + EXE)
        for op, pf in ([] if "tbo" in a.skip else ops):
            for state in ("off", "on"):
                key = "%s_%s_%s" % (pn, op, state); p = os.path.join(O, "tbo_%s.txt" % key)
                if not os.path.exists(tbo):
                    res["tbo"][key] = "test-backend-ops missing"; continue
                cmd = [tbo, "test", "-o", op, "-b", dev] + (["-p", pf] if pf else [])
                rc, dt = run(cmd, p, env_with(B, {sw: "1"} if state == "on" else {}, vk), 3600)
                res["tbo"][key] = {"rc": rc, "s": round(dt), "summary": [x for x in grep(p, "tests passed", "Backend " + dev) if x][-2:],
                                   "fail_lines": len(grep(p, "FAIL")), "switch_log": len(grep(p, sw + "=1"))}
                log("tbo", key, res["tbo"][key])
        # 1b. kernel-level engagement proof (pp512, off / on)
        if "proof" not in a.skip:
            try:
                res.setdefault("proof", {})[pn] = kernel_proof(pn, B, sw, km, O, vk)
            except Exception as ex:  # noqa: BLE001
                res.setdefault("proof", {})[pn] = {"error": repr(ex)}
            log("proof", pn, json.dumps(res["proof"][pn])[:1500])
        # 2. KLD at Studio's batch (-ub 512), f16 KV: base (off), on vs base, A/A off vs base
        ppl = os.path.join(B, "llama-perplexity" + EXE)
        if "kld" not in a.skip:
            if not os.path.exists(ppl):
                res["kld"][pn] = "llama-perplexity missing"
            else:
                bb = os.path.join(W, "kld_%s.bin" % pn)
                base = [ppl, "-m", km, "-f", os.path.join(HERE, "kld.txt"), "-c", KCTX.get(pn, "8192"), "-b", "2048", "-ub", "512", "-ngl", "99", "-fa", "on",
                        "--chunks", "4", "-lv", "4", "-lm", "none", "--kl-divergence-base", bb]
                f = lambda s: os.path.join(O, "kld_%s_%s.txt" % (pn, s))  # noqa: E731
                rc0, _ = run(base, f("base"), env_with(B, None, vk), 3600)
                rc1, _ = run(base + ["--kl-divergence"], f("on"), env_with(B, {sw: "1"}, vk), 3600)
                rca, _ = run(base + ["--kl-divergence"], f("aa"), env_with(B, None, vk), 3600)
                st = ("Mean    KLD", "Same top p", "Mean PPL(Q)/", "Maximum KLD", "99.0%   KLD")
                res["kld"][pn] = {"rc": [rc0, rc1, rca], "switch_log": {s: len(grep(f(s), sw + "=1")) for s in ("base", "on", "aa")},
                                  "on": grep(f("on"), *st), "aa": grep(f("aa"), *st)}
                log("kld", pn, res["kld"][pn])
                try:
                    os.remove(bb)
                except Exception:
                    pass
        # 3. timing + greedy text identity
        for tag, mm, scens in tims:
            g = "t_%s_%s" % (pn, tag)
            files = [mm] + ([mm.replace("00001-of", "00002-of")] if "00001-of" in mm else [])
            arms = []
            for nm, v in (("P0", "0"), ("P1", "1"), ("P0_aa", "0")):
                e = {sw: v}
                if WIN:
                    e["PATH"] = B + os.pathsep + os.environ.get("PATH", "")
                else:
                    e["LD_LIBRARY_PATH"] = B + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
                if vk:
                    e["HIP_VISIBLE_DEVICES"] = ""
                arms.append({"name": nm, "cmd": [os.path.join(B, "llama-server" + EXE), "-m", mm, "--host", "127.0.0.1", "--port", str(F.PORT)] + SRV,
                             "port": F.PORT, "ready_s": 1800, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, "env": e, "files": files})
            plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": a.rounds, "groups": [{"name": g, "arms": arms}], "scens": scens,
                    "mem": "none" if WIN else "amdgpu", "idle_mib": 10 ** 9}
            pp = os.path.join(O, "plan_%s.json" % g); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
            rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, O])
            d = os.path.join(O, g)
            r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, "P0"], capture_output=True, text=True, encoding="utf-8", errors="replace")
            open(os.path.join(O, g + ".md"), "w", encoding="utf-8").write(r.stdout + r.stderr); log(g, "\n" + r.stdout)
            rj = os.path.join(d, "rows.jsonl")
            lines = open(rj, encoding="utf-8").read().splitlines() if os.path.exists(rj) else []
            rows = [json.loads(ln) for ln in lines if '"status": "ok"' in ln]
            by = collections.defaultdict(dict)
            for x in rows:
                by[(x["round"], x["scen"], x.get("turn", 0))][x["arm"]] = x["sha"]
            pairs = lambda p, q: (sum(1 for v in by.values() if v.get(p) and v.get(q) and v[p] == v[q]), sum(1 for v in by.values() if v.get(p) and v.get(q)))  # noqa: E731
            sl = {nm: sum(1 for fl in glob.glob(os.path.join(d, "srv_%s_r*.log" % nm)) if grep(fl, sw + "=1")) for nm in ("P0", "P1", "P0_aa")}
            pre = collections.defaultdict(list)
            for x in rows:
                if x.get("scen", "").startswith("d") and x["scen"] != "d0" and x.get("pp"):
                    pre[(x["arm"], x["scen"])].append(x["pp"])
            med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
            res.setdefault("prefill_at_depth", {})[g] = {"%s %s" % k: round(med(v), 1) for k, v in sorted(pre.items())}
            kvw = {nm: sum(len(grep(fl, KVW)) for fl in glob.glob(os.path.join(d, "srv_%s_r*.log" % nm))) for nm in ("P0", "P1", "P0_aa")}
            res["timing"][g] = {"kv_rows_warning_lines": kvw, "rc": rc, "P0==P1": pairs("P0", "P1"), "P0==P0_aa": pairs("P0", "P0_aa"), "P1==P0_aa": pairs("P1", "P0_aa"),
                                "switch_log_server_logs": sl, "ok": len(rows),
                                "non_ok": sum(1 for ln in lines if '"status": "ok"' not in ln and '"status": "peak"' not in ln)}
            log("timing", g, res["timing"][g])
            json.dump(res, open(os.path.join(O, "p3_result.json"), "w", encoding="utf-8"), indent=1)
    json.dump(res, open(os.path.join(O, "p3_result.json"), "w", encoding="utf-8"), indent=1)
    print("=== P3AMD DONE ===", flush=True)


if __name__ == "__main__":
    main()

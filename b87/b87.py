#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""b87.py (o1 r67, QUEUE row 87): AMD CI gfx1151 Windows Vulkan driver for a2 r20 20-ink-vk-indexed
(Studio UNSLOTH_INKLING2_VK_INDEXED=1, Studio-only change: Auto prices the indexed Vulkan FA scratch of Inkling-2-Mini
instead of the banded fallback, so Auto context goes 576,256 -> 1,048,576 with the same slots / KV / drafter).

No llama.cpp build: release binaries b13171-mix-e627525 Windows Vulkan (bundle 4's), whose ggml-vulkan.dll carries the
`data_bias_idx\\0` shader string and whose llama.dll carries both banded-position markers (checked on CPU, o1 r67).
Studio = public unsloth at STUDIO_SHA (+ the rebased patch for the unset / on / zero captures, unpatched for main).

Phase a (short ticket, ~55 min):
  step 0  plan-only captures main / unset / on / zero (Studio's own resolver + planner, the real binary for --help/--list-devices).
          ENGAGEMENT GATE: main == unset == zero byte-identical (argv + added env), on differs ONLY in the -c value, on -c is
          1048576 and > unset -c, and the on capture's Studio log has ENGAGE. Miss -> VOID_NO_ENGAGEMENT, exit 3, no timing.
  timing  arms unset / on / zero (zero = A/A of unset, identical argv) rotated by h8bench x R rounds, fresh server per launch:
          pp8k / d0 / d16k / chat (greedy, temperature 0: per-round text sha is the identity check).
  acc     one fresh launch per arm: greedy 128 tokens after an 8K and a 16K prompt with top-20 logprobs; on and zero are compared
          token by token to unset (first divergence, top-20 KL, max |dlogprob|).
Phase b (long ticket): the on arm only. Studio's on argv, multi-turn chat fill of ~64K-token turns (prefix reused, same as the
  chat scenario) up to ~1,040,000 tokens or the time budget, a needle in turn 0 and a recall question at the deepest point;
  per turn: tokens processed, wall, host available MiB, Windows GPU dedicated usage, server-log allocation errors.
The server log's `llama_context: n_ctx = N` is the runtime engagement line. b87summ.py writes VERDICT.md.

  python -u b87.py --work W --art-vk b87/app-b13171-mix-e627525-windows-x64-vulkan.zip --phase a [--rounds 4] [--budget-min 55]
  python -u b87.py --work W --art-vk ... --phase b [--budget-min 215]
"""
import argparse, concurrent.futures as cf, json, math, os, re, subprocess, sys, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import b4 as B4  # noqa: E402  (bundle 4 helpers: capture / mk_arm / run_group / unpack_art)
import f3amd as F  # noqa: E402
import h8bench as H  # noqa: E402
import qbench as Q  # noqa: E402

STUDIO_SHA = "8d1760bd037fc0dd2957dfd6a88a1a022dd7daf3"
PATCH = "20-ink-vk-indexed.r67.patch"
SW = "UNSLOTH_INKLING2_VK_INDEXED"
ENGAGE = "Inkling 2 Vulkan indexed FA pricing enabled for one-slot F16 plans"
ON_CTX = 1048576
SCENS = ["pp8k", "d0", "d16k", "chat"]
ALLOC_RE = re.compile(r"ErrorOutOfDeviceMemory|ErrorOutOfHostMemory|ErrorDeviceLost|DEVICE_LOST|failed to allocate|"
                      r"out of memory|vk::\w+Error|GGML_ASSERT|failed to create context|bad_alloc", re.I)
NEEDLE = "Remember this for later: the vault passcode is 7319-AZURE-58."
log = F.log


def opt_val(argv, flag):
    return argv[argv.index(flag) + 1] if argv and flag in argv and argv.index(flag) + 1 < len(argv) else None


def without(argv, flag):
    a = list(argv or [])
    if flag in a:
        i = a.index(flag); del a[i:i + 2]
    return a


def studio_log_text(O, lab):
    out = ""
    for p in (os.path.join(O, "sargv", lab + ".log"), os.path.join(O, "sargv", "studio_home", lab, "studio.log")):
        if os.path.exists(p):
            out += open(p, encoding="utf-8", errors="replace").read()
    return out


def gate(O, clean, caps):
    """Engagement gate on the plan-only captures; returns (ok, detail). Pure: tested on CPU replays (proof/)."""
    g = lambda k: clean.get(k)  # noqa: E731
    env = lambda k: B4.senv_of(caps.get(k) or {})  # noqa: E731
    d = {"main_eq_unset": g("vk_main") is not None and g("vk_main") == g("vk_unset") and env("vk_main") == env("vk_unset"),
         "zero_eq_unset": g("vk_zero") is not None and g("vk_zero") == g("vk_unset") and env("vk_zero") == env("vk_unset")}
    if g("vk_unset") is None or g("vk_on") is None:
        d["why"] = "missing capture"; return False, d
    d["unset_ctx"], d["on_ctx"] = opt_val(g("vk_unset"), "-c"), opt_val(g("vk_on"), "-c")
    d["unset_np"], d["on_np"] = opt_val(g("vk_unset"), "--parallel"), opt_val(g("vk_on"), "--parallel")
    d["only_ctx_differs"] = without(g("vk_unset"), "-c") == without(g("vk_on"), "-c") and env("vk_unset") == env("vk_on")
    d["drafter"] = [opt_val(g("vk_on"), "--spec-type"), os.path.basename(opt_val(g("vk_on"), "--model-draft") or "")]
    d["engage_line"] = ENGAGE in studio_log_text(O, "vk_on")
    d["engage_line_unset"] = ENGAGE in studio_log_text(O, "vk_unset") or ENGAGE in studio_log_text(O, "vk_zero")
    try:
        ctx_ok = int(d["on_ctx"]) == ON_CTX and int(d["unset_ctx"]) < ON_CTX
    except (TypeError, ValueError):
        ctx_ok = False
    ok = bool(d["main_eq_unset"] and d["zero_eq_unset"] and d["only_ctx_differs"] and ctx_ok and d["engage_line"]
              and not d["engage_line_unset"] and d["on_np"] == d["unset_np"] == "1")
    if not ok:
        d["why"] = "on argv did not engage as planned (see fields)"
    return ok, d


# ------------------------------------------------------------------ server helpers (stdlib)
def post(port, path, body, timeout):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def start(arm, O, tag):
    lp = os.path.join(O, "srv_%s.log" % tag)
    lf = open(lp, "w", encoding="utf-8", errors="replace")
    env = dict(os.environ); env.update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if H.WIN else {"start_new_session": True}
    t0 = time.time(); p = subprocess.Popen(arm["cmd"], stdout=lf, stderr=subprocess.STDOUT, env=env, **kw)
    while time.time() - t0 < arm.get("ready_s", 1500):
        if p.poll() is not None:
            break
        if Q.health(arm["port"], "/health"):
            return p, lf, lp, round(time.time() - t0, 1)
        time.sleep(1)
    return p, lf, lp, None


def stop(p, lf):
    H.kill_tree(p); lf.close(); time.sleep(3)


def srv_facts(lp):
    t = open(lp, encoding="utf-8", errors="replace").read() if os.path.exists(lp) else ""
    ctx = re.findall(r"llama_context: n_ctx\s+=\s+(\d+)", t)
    return {"n_ctx": [int(x) for x in ctx][:2], "alloc_errors": sorted(set(m.group(0) for m in ALLOC_RE.finditer(t)))[:8],
            "compute_buffers": re.findall(r"(\w+) compute buffer size =\s+([\d.]+) MiB", t)[:6],
            "kv_buffers": re.findall(r"(\w+) KV buffer size =\s+([\d.]+) MiB", t)[:4]}


def gpu_dedicated_mib():
    """Windows: summed `GPU Adapter Memory(*)\\Dedicated Usage` (bytes) in MiB; -1 if unreadable. Linux: amdgpu sysfs."""
    if not H.WIN:
        return H.mem_now("amdgpu")[0]
    try:
        o = subprocess.run(["typeperf", r"\GPU Adapter Memory(*)\Dedicated Usage", "-sc", "1"], capture_output=True, text=True, timeout=30).stdout
        rows = [ln for ln in o.splitlines() if ln.startswith('"') and re.search(r'\d', ln.split(",", 1)[-1])]
        vals = [float(x.strip('"')) for x in rows[-1].split(",")[1:] if x.strip('"').replace(".", "", 1).isdigit()] if rows else []
        return int(sum(vals)) >> 20 if vals else -1
    except Exception:
        return -1


# ------------------------------------------------------------------ phase a: accuracy probes
def probe(port, text, n=128):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_p": 1, "seed": 1, "stream": False,
            "logprobs": True, "top_logprobs": 20}
    body.update(F.EX)
    r = post(port, "/v1/chat/completions", body, 3600)
    ch = (r.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    lp = ((ch.get("logprobs") or {}).get("content")) or []
    toks = [[t.get("token"), t.get("logprob"), [[x.get("token"), x.get("logprob")] for x in (t.get("top_logprobs") or [])]] for t in lp]
    return {"text": (m.get("reasoning_content") or "") + (m.get("content") or ""), "toks": toks, "usage": r.get("usage"), "timings": r.get("timings")}


def compare(ref, arm):
    """Token-by-token vs the reference: identical text?, first divergence, top-20 KL(ref || arm) and max |dlogprob| over the
    common prefix, ref top1-top2 margin at the divergence (near tie < 0.5 nat). Pure (synthetic tests in proof/)."""
    a, b = ref.get("toks") or [], arm.get("toks") or []
    res = {"text_identical": ref.get("text") == arm.get("text"), "n_ref": len(a), "n_arm": len(b), "have_logprobs": bool(a and b)}
    kls, dmax, div = [], 0.0, None
    for i in range(min(len(a), len(b))):
        if a[i][0] != b[i][0]:
            div = i; break
        pr = {t: math.exp(l) for t, l in a[i][2] if l is not None}
        pa = {t: math.exp(l) for t, l in b[i][2] if l is not None}
        if not pr or not pa:
            continue
        floor = min(pa.values())
        kl = sum(p * (math.log(p) - math.log(max(pa.get(t, floor), 1e-12))) for t, p in pr.items())
        rr, ra = max(0.0, 1 - sum(pr.values())), max(0.0, 1 - sum(pa.values()))
        if rr > 1e-9:
            kl += rr * (math.log(rr) - math.log(max(ra, 1e-12)))
        kls.append(max(0.0, kl))
        if a[i][1] is not None and b[i][1] is not None:
            dmax = max(dmax, abs(a[i][1] - b[i][1]))
    if div is None and len(a) != len(b):
        div = min(len(a), len(b))
    res.update({"first_div": div, "kl_mean": sum(kls) / len(kls) if kls else None, "kl_max": max(kls) if kls else None,
                "dlogprob_max": dmax, "n_cmp": len(kls)})
    if div is not None and div < len(a) and len(a[div][2]) >= 2:
        top = sorted((l for _, l in a[div][2] if l is not None), reverse=True)
        res["ref_margin_at_div"] = top[0] - top[1] if len(top) >= 2 else None
    return res


def phase_acc(O, arms, P):
    texts = {"p8k": P["rounds"][0]["pp8k"] + "\n\nSummarize the text above in five sentences.",
             "p16k": P["rounds"][1]["d16k"] + "\n\nSummarize the text above in five sentences."}
    out = {}
    for arm in arms:
        p, lf, lp, load_s = start(arm, O, "acc_" + arm["name"])
        r = {"load_s": load_s}
        if load_s is not None:
            for k, t in texts.items():
                try:
                    r[k] = probe(arm["port"], t)
                except Exception as e:
                    r[k] = {"err": str(e)[:300]}
        stop(p, lf); r["srv"] = srv_facts(lp); out[arm["name"]] = r
        log("acc", arm["name"], "load", load_s, json.dumps(r["srv"])[:600])
    cmp = {}
    for nm in ("on", "zero"):
        for k in texts:
            ref, x = (out.get("unset") or {}).get(k) or {}, (out.get(nm) or {}).get(k) or {}
            cmp["%s_%s" % (nm, k)] = compare(ref, x) if ref.get("toks") or ref.get("text") else {"err": "no reference"}
    json.dump(out, open(os.path.join(O, "acc_raw.json"), "w", encoding="utf-8"))
    return {"cmp": cmp, "srv": {k: v.get("srv") for k, v in out.items()}, "load_s": {k: v.get("load_s") for k, v in out.items()}}


# ------------------------------------------------------------------ phase b: deep fill on the on arm
def phase_fill(O, arm, budget_min, chunk_tok=65536, target=1040000):
    fill = {"steps": [], "target": target, "chunk_tok": chunk_tok}
    t_start = time.time(); deadline = t_start + budget_min * 60
    p, lf, lp, load_s = start(arm, O, "fill_on")
    fill["load_s"] = load_s; fill["avail_before_mib"] = H.avail_mib(); fill["gpu_ded_before_mib"] = gpu_dedicated_mib()
    if load_s is None:
        fill["status"] = "no_server"; stop(p, lf); fill["srv"] = srv_facts(lp); return fill
    msgs, depth, cpt, k, last_s, last_new = [], 0, 3.1, 0, None, None
    while True:
        want = min(chunk_tok, target - depth - 4096)
        if want < 2048:
            break
        if last_s is not None:
            # next step costs at least last_s scaled by the depth growth; stop when it would overrun the budget
            proj = last_s * (want / max(1, last_new)) * (1 + (want / max(1, depth)))
            if time.time() + 1.15 * proj + 300 > deadline:
                fill["stop_reason"] = "budget (projected %.0f s, left %.0f s)" % (proj, deadline - time.time()); break
        body = Q.words(9000 + k, int(want * 3.1 / cpt))
        u = (NEEDLE + "\n\n" if k == 0 else "") + "Part %d of a long file follows.\n" % (k + 1) + body + "\nReply with the single word OK."
        msgs.append({"role": "user", "content": u})
        t = time.time()
        try:
            row, txt = Q.chat(arm["port"], msgs, 4, F.EX)
        except Exception as e:
            fill["steps"].append({"k": k, "err": str(e)[:300], "alive": p.poll() is None, "s": round(time.time() - t, 1)})
            fill["status"] = "request_error"; break
        msgs.append({"role": "assistant", "content": txt})
        last_s = time.time() - t; npr = row.get("n_prompt") or 0; new = row.get("srv_n_prompt") or 0
        if k == 0 and npr:
            cpt = max(1.5, min(6.0, len(u) / npr))
        st = {"k": k, "depth": npr, "new": new, "s": round(last_s, 1), "pp": round(new / last_s, 1) if last_s else None,
              "reused": (npr - new) if npr else None, "avail_mib": H.avail_mib(), "gpu_ded_mib": gpu_dedicated_mib(), "alive": p.poll() is None}
        fill["steps"].append(st); log("fill", json.dumps(st))
        json.dump(fill, open(os.path.join(O, "fill.json"), "w", encoding="utf-8"), indent=1)
        depth, last_new, k = npr or depth, max(1, new), k + 1
        if new > 1.5 * want + 4096 and k > 1:
            fill["prefix_reuse_lost_at"] = k - 1  # re-processed the whole history: note it, keep going under the budget
    fill.setdefault("status", "ok")
    fill["depth"] = depth
    if fill["status"] == "ok" and p.poll() is None:
        msgs.append({"role": "user", "content": "What is the vault passcode given at the very beginning of this conversation? Answer with the passcode only."})
        try:
            row, txt = Q.chat(arm["port"], msgs, 24, F.EX)
            fill["recall"] = {"text": txt[:200], "ok": "7319" in txt and "AZURE" in txt.upper(), "depth": row.get("n_prompt"), "ttft": row.get("ttft"),
                              "dec": row.get("dec")}
        except Exception as e:
            fill["recall"] = {"err": str(e)[:300], "ok": False}
    fill["avail_min_mib"] = min([s.get("avail_mib", 10 ** 9) for s in fill["steps"] if s.get("avail_mib", -1) >= 0] or [-1])
    fill["gpu_ded_max_mib"] = max([s.get("gpu_ded_mib", -1) for s in fill["steps"]] or [-1])
    fill["alive_end"] = p.poll() is None
    stop(p, lf); fill["srv"] = srv_facts(lp); fill["wall_s"] = round(time.time() - t_start)
    return fill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--art-vk", required=True)
    ap.add_argument("--phase", choices=("a", "b"), default="a"); ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--budget-min", type=float, default=55)
    a = ap.parse_args()
    B4.T0 = time.time()
    F.load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    st = {"os": "windows", "row": "87", "phase": a.phase, "studio_sha": STUDIO_SHA, "notes": [], "groups": {}}
    sp = os.path.join(O, "b87_status.json")
    save = lambda: json.dump(st, open(sp, "w", encoding="utf-8"), indent=1)  # noqa: E731
    done = lambda rc: (save(), subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "b87summ.py"), O]), print("=== B87 DONE ===", flush=True), rc)[-1]  # noqa: E731
    mj, links = F.model_jobs(W, ["ink"], False)
    with cf.ThreadPoolExecutor(8) as ex:
        fs = [ex.submit(F.fetch, *j) for j in mj]
        capf = ex.submit(F.capture_python, W, O)
        for f in fs:
            try:
                log(f.result())
            except Exception as e:
                log("FETCH FAILED", e); st["notes"].append("fetch failed: %s" % e)
        cap_py, cap_gpu = capf.result()
    for s_, d in links:
        os.makedirs(os.path.dirname(d), exist_ok=True); F.link(s_, d)
    md = os.path.join(W, "m", "ink"); M = os.path.join(md, "Inkling-2-Mini-UD-Q4_K_XL.gguf")
    files = [M, os.path.join(md, "dspark-Inkling-2-Mini-Q8_0_Old.gguf")]
    st["torch_gpu"] = cap_gpu; log("setup done in %.0f s" % (time.time() - B4.T0))
    try:
        binp = B4.unpack_art(W, a.art_vk, "vk")
    except Exception as e:
        st["notes"].append("bins: %s" % e); st["verdict_hint"] = "HARNESS"; return done(1)
    out = F.probe("vk", binp, O)
    if not F.has_gpu(out, vk=True):
        st["notes"].append("vk lists no GPU device"); st["verdict_hint"] = "HARNESS"; return done(1)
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
            raise RuntimeError("patch did not apply at %s" % STUDIO_SHA)
        be, bem = os.path.join(src, "studio", "backend"), os.path.join(srcm, "studio", "backend")
        sb = os.path.join(binp, "llama-server" + B4.EXE)
        for lab, b_, envs in (("vk_main", bem, []), ("vk_unset", be, []), ("vk_on", be, [SW + "=1"]), ("vk_zero", be, [SW + "=0"])):
            caps[lab] = B4.capture(cap_py, b_, sb, M, lab, O, envs)
        # the patch's device test reads Studio's own Vulkan probe rows (name must match 8060S, is_igpu, type_known): keep them
        r = subprocess.run([cap_py, "-X", "utf8", os.path.join(be, "core", "inference", "_vulkan_probe.py"), binp], capture_output=True,
                           text=True, timeout=120, encoding="utf-8", errors="replace", env=F.env_for(binp))
        open(os.path.join(O, "vk_probe.txt"), "w", encoding="utf-8").write("rc %s\n%s\n%s" % (r.returncode, r.stdout, r.stderr[-2000:]))
        st["vk_probe"] = r.stdout.strip()[:600]
    except Exception as e:
        log("studio capture failed", type(e).__name__, e); st["notes"].append("studio capture failed: %s" % e)
    clean = {k: F.clean(v["argv"], md) if v.get("argv") else None for k, v in caps.items()}
    json.dump(clean, open(os.path.join(O, "STUDIO_argv.json"), "w", encoding="utf-8"), indent=1)
    ok, gd = gate(O, clean, caps)
    st["gate"] = gd; st["gate_ok"] = ok; st["avail_at_capture_mib"] = H.avail_mib(); save()
    log("ENGAGEMENT GATE", "PASS" if ok else "FAIL", json.dumps(gd)[:1500])
    if not ok:
        st["verdict_hint"] = "VOID_NO_ENGAGEMENT"; return done(3)
    se_u, se_on = B4.senv_of(caps["vk_unset"]), B4.senv_of(caps["vk_on"])
    unset, on = clean["vk_unset"], clean["vk_on"]
    if a.phase == "b":
        st["fill"] = phase_fill(O, B4.mk_arm("on", binp, on, M, files, se_on), a.budget_min - (time.time() - B4.T0) / 60 - 5)
        st["wall_s"] = round(time.time() - B4.T0); return done(0)
    arms = [B4.mk_arm("unset", binp, unset, M, files, se_u), B4.mk_arm("on", binp, on, M, files, se_on), B4.mk_arm("zero", binp, unset, M, files, se_u)]
    g = B4.run_group(O, "ink", arms, a.rounds, SCENS, a.budget_min - 8, 150.0)
    st["groups"]["ink"] = g; save()
    try:
        st["acc"] = phase_acc(O, arms, json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8")))
    except Exception as e:
        st["notes"].append("acc failed: %s" % e)
    st["wall_s"] = round(time.time() - B4.T0)
    return done(0)


if __name__ == "__main__":
    sys.exit(main())

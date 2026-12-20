#!/usr/bin/env python3
"""summ_rocprof.py --trace-dir D --run run.json --out PREFIX: rank the kernels of the measured pp8k request in a rocprofv3 trace.

Input: rocprofv3 CSV (ROCm 6.2+ / 7.x rocprofiler-sdk layout; found recursively under D):
  *kernel_trace.csv       Kind, Agent_Id, Queue_Id, Stream_Id, Thread_Id, Dispatch_Id, Kernel_Id, Kernel_Name, Correlation_Id,
                          Start_Timestamp, End_Timestamp, LDS_Block_Size, Scratch_Size, VGPR_Count, ..., Grid_Size_X/Y/Z (ns)
  *memory_copy_trace.csv  Kind, Direction, Stream_Id, Source_Agent_Id, Destination_Agent_Id, Correlation_Id, Start_Timestamp, End_Timestamp
  run.json (rocprof_pp8k.py): traced.pp8k.t_start / t_end = {boottime, monotonic, realtime} ns taken right before / after the
  measured HTTP request, traced.warmup the same for the warmup request, untraced[*].pp8k timings.

Window (documented method, printed as "window_method"):
  1. markers: for each clock domain, window = [t_start, t_end] of the measured request; the domain whose window holds the most
     kernel busy time wins (the trace's clock is the one where the kernels land inside the request); needs >= 100 kernels.
  2. fallback "cluster": kernels split into clusters at gaps > 1.0 s; the cluster with the largest busy time that starts after
     the first cluster of the post-load phase (i.e. not the first kernel cluster after the warmup) wins; window = its first
     kernel start .. last kernel end. Used when no marker domain holds >= 100 kernels.
Outputs PREFIX.md and PREFIX.json: top 25 kernels, buckets, GPU idle = window minus union of kernel intervals (also for the
active span = first..last kernel in the window), memcpy in the window, traced vs untraced pp8k tok/s.
Verdict VOID if: no kernels in the window, kernel coverage of the window < 50%, or the traced request failed.
Note: llama.cpp's MoE mul_mat_id runs the same mul_mat_q / mul_mat_vec_q templates as dense matmuls, so MMQ time includes the
expert GEMMs; the MoE bucket holds only the routing / gather / scatter kernels (ids helper, topk, argsort, get_rows, contiguous copies).
"""
import argparse, csv, glob, json, os, re, statistics, sys

BUCKETS = [  # first match wins (order matters)
    ("MoE routing / expert gather", r"mmq_ids|mmid|_ids_helper|mul_mat_id|topk_moe|argsort|k_get_rows|get_rows|copy_src1_to_contiguous|"
                                    r"copy_dst_from_contiguous|k_compute_batched_ptrs|moe"),
    ("GDN / ssm / linear attention", r"gated_delta|delta_net|gdn|ssm_conv|ssm_scan|rwkv|wkv|gla_|linear_attn|l2_norm|conv1d|short_conv"),
    ("flash attention", r"flash_attn|fattn|flash"),
    ("MMQ / mmvq / matmul", r"mul_mat_q|mul_mat_vec|mmvq|mmq|mmvf|mul_mat|gemm|gemv|Cijk_|wmma|quantize_q8_1|quantize_mmq|dequantize|"
                            r"convert_unary|hipblas|rocblas|tensile"),
    ("rms_norm / elementwise", r"rms_norm|norm_f32|\bnorm|k_bin_bcast|bin_bcast|unary|silu|swiglu|geglu|gelu|sigmoid|softplus|scale|rope|"
                               r"soft_max|softmax|add|mul_|sum_rows|exp|clamp|sqr|op_"),
    ("copies / memcpy", r"cpy|copy|set_rows|concat|memcpy|memset|fillBuffer|copyBuffer|__amd_rocclr|transpose|cont"),
]
BRE = [(n, re.compile(p, re.I)) for n, p in BUCKETS]


def bucket(name):
    for n, r in BRE:
        if r.search(name):
            return n
    return "other"


def short(name, n=110):
    s = re.sub(r"\s+", " ", name.strip())
    s = re.sub(r"^void ", "", s)
    if s.endswith(")"):  # drop the trailing (parameter list), matched from the end so "(ggml_type)12" template args survive
        depth = 0
        for i in range(len(s) - 1, -1, -1):
            depth += {")": 1, "(": -1}.get(s[i], 0)
            if depth == 0:
                s = s[:i].rstrip() or s
                break
    return s if len(s) <= n else s[: n - 3] + "..."


def read_csv(paths, need=("Start_Timestamp", "End_Timestamp")):
    rows = []
    for p in paths:
        with open(p, newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                try:
                    s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
                except (KeyError, ValueError):
                    continue
                if e >= s:
                    rows.append((s, e, r))
    rows.sort(key=lambda x: x[0])
    return rows


def union_len(iv, lo, hi):
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted((max(s, lo), min(e, hi)) for s, e in iv if e > lo and s < hi):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def clusters(k, gap_ns):
    out, cur, last_end = [], [], None
    for s, e, r in k:
        if cur and s - last_end > gap_ns:
            out.append(cur); cur = []; last_end = None
        cur.append((s, e, r)); last_end = e if last_end is None else max(last_end, e)
    if cur:
        out.append(cur)
    return out


def pick_window(k, run):
    tr = (run or {}).get("traced") or {}
    pp = tr.get("pp8k") or {}
    best = None
    for dom in ("boottime", "monotonic", "realtime"):
        try:
            lo, hi = int(pp["t_start"][dom]), int(pp["t_end"][dom])
        except (KeyError, TypeError, ValueError):
            continue
        ins = [(s, e) for s, e, _ in k if s >= lo and e <= hi]
        busy = union_len(ins, lo, hi)
        if len(ins) >= 100 and (best is None or busy > best[3]):
            best = (dom, lo, hi, busy, len(ins))
    if best:
        return {"method": "markers:%s" % best[0], "lo": best[1], "hi": best[2], "kernels_in": best[4]}
    cl = clusters(k, int(1.0e9))
    if not cl:
        return None
    busy = [union_len([(s, e) for s, e, _ in c], c[0][0], max(e for _, e, _ in c)) for c in cl]
    cand = list(range(1, len(cl))) if len(cl) > 1 else [0]  # skip the first cluster (load / reserve) when there is more than one
    i = max(cand, key=lambda j: busy[j])
    c = cl[i]
    return {"method": "cluster(gap>1s, largest busy of %d clusters, idx %d)" % (len(cl), i), "lo": c[0][0], "hi": max(e for _, e, _ in c),
            "kernels_in": len(c)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    run = json.load(open(a.run, encoding="utf-8")) if a.run and os.path.exists(a.run) else {}
    kp = sorted(glob.glob(os.path.join(a.trace_dir, "**", "*kernel_trace.csv"), recursive=True))
    mp = sorted(glob.glob(os.path.join(a.trace_dir, "**", "*memory_copy_trace.csv"), recursive=True))
    res = {"kernel_csv": kp, "memcpy_csv": mp, "void_reasons": []}
    k = read_csv(kp)
    m = read_csv(mp)
    res["kernels_total"] = len(k); res["memcpy_total"] = len(m)
    tr = run.get("traced") or {}
    if run and tr.get("status") != "ok":
        res["void_reasons"].append("traced run status %s" % tr.get("status"))
    w = pick_window(k, run) if k else None
    if not w:
        res["void_reasons"].append("no kernels in the trace")
    else:
        lo, hi = w["lo"], w["hi"]
        win = [(s, e, r) for s, e, r in k if s < hi and e > lo]
        wns = hi - lo
        kiv = [(s, e) for s, e, _ in win]
        ku = union_len(kiv, lo, hi)
        a_lo, a_hi = (min(s for s, _ in kiv), max(e for _, e in kiv)) if kiv else (lo, hi)
        mwin = [(s, e) for s, e, _ in m if s < hi and e > lo]
        per = {}
        for s, e, r in win:
            nm = r.get("Kernel_Name", "?")
            d = per.setdefault(nm, [0, 0])
            d[0] += 1; d[1] += min(e, hi) - max(s, lo)
        tot_k = sum(v[1] for v in per.values())
        top = sorted(per.items(), key=lambda x: -x[1][1])[: a.top]
        bk = {}
        for nm, (c, t) in per.items():
            b = bk.setdefault(bucket(nm), [0, 0]); b[0] += c; b[1] += t
        res.update({
            "window_method": w["method"], "window_ms": round(wns / 1e6, 3), "kernels_in_window": len(win),
            "kernel_sum_ms": round(tot_k / 1e6, 3), "kernel_union_ms": round(ku / 1e6, 3),
            "coverage": round(ku / wns, 4) if wns else 0.0, "gpu_idle_ms": round((wns - ku) / 1e6, 3),
            "active_span_ms": round((a_hi - a_lo) / 1e6, 3), "active_idle_ms": round(((a_hi - a_lo) - union_len(kiv, a_lo, a_hi)) / 1e6, 3),
            "lead_ms": round((a_lo - lo) / 1e6, 3), "tail_ms": round((hi - a_hi) / 1e6, 3),
            "memcpy_in_window": len(mwin), "memcpy_union_ms": round(union_len(mwin, lo, hi) / 1e6, 3),
            "kernel_or_memcpy_union_ms": round(union_len(kiv + mwin, lo, hi) / 1e6, 3),
            "top": [{"name": short(nm), "bucket": bucket(nm), "calls": c, "total_ms": round(t / 1e6, 3), "pct_window": round(100 * t / wns, 2),
                     "avg_us": round(t / c / 1e3, 1)} for nm, (c, t) in top],
            "buckets": sorted([{"bucket": b, "calls": c, "total_ms": round(t / 1e6, 3), "pct_window": round(100 * t / wns, 2),
                                "pct_kernel": round(100 * t / tot_k, 2) if tot_k else 0} for b, (c, t) in bk.items()], key=lambda x: -x["total_ms"]),
        })
        if not win:
            res["void_reasons"].append("no kernels in the window")
        if res["coverage"] < 0.5:
            res["void_reasons"].append("kernel coverage %.1f%% of the window < 50%%" % (100 * res["coverage"]))
    # traced vs untraced
    up = [((x.get("pp8k") or {}).get("prompt_per_second")) for x in run.get("untraced") or [] if x.get("status") == "ok"]
    up = [x for x in up if x]
    tp = (tr.get("pp8k") or {}).get("prompt_per_second")
    res["untraced_pp_tps"] = up; res["traced_pp_tps"] = tp
    res["untraced_prompt_ms"] = [(x.get("pp8k") or {}).get("prompt_ms") for x in run.get("untraced") or []]
    res["traced_prompt_ms"] = (tr.get("pp8k") or {}).get("prompt_ms")
    if up and tp:
        res["overhead_ratio"] = round(statistics.median(up) / tp, 3)  # >1 = traced slower
        res["overhead_flag"] = res["overhead_ratio"] > 1.3
    res["verdict"] = "VOID" if res["void_reasons"] else "OK"
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    L = ["# rocprofv3 pp8k kernel summary: %s" % res["verdict"], ""]
    if res["void_reasons"]:
        L += ["VOID reasons: " + "; ".join(res["void_reasons"]), ""]
    if w:
        L += ["window: %s, %.1f ms, %d kernels (sum %.1f ms, union %.1f ms), coverage %.1f%%, GPU idle %.1f ms" % (
            res["window_method"], res["window_ms"], res["kernels_in_window"], res["kernel_sum_ms"], res["kernel_union_ms"],
            100 * res["coverage"], res["gpu_idle_ms"]),
              "active span (first..last kernel): %.1f ms, idle inside %.1f ms; lead %.1f ms, tail %.1f ms (HTTP / tokenize / host)" % (
            res["active_span_ms"], res["active_idle_ms"], res["lead_ms"], res["tail_ms"]),
              "memcpy in window: %d, union %.1f ms; kernel+memcpy union %.1f ms" % (res["memcpy_in_window"], res["memcpy_union_ms"],
                                                                                 res["kernel_or_memcpy_union_ms"]), "",
              "| bucket | calls | total ms | % window | % kernel |", "|---|---:|---:|---:|---:|"]
        L += ["| %s | %d | %.2f | %.2f | %.2f |" % (b["bucket"], b["calls"], b["total_ms"], b["pct_window"], b["pct_kernel"]) for b in res["buckets"]]
        L += ["", "| # | kernel | bucket | calls | total ms | % window | avg us |", "|---:|---|---|---:|---:|---:|---:|"]
        L += ["| %d | `%s` | %s | %d | %.2f | %.2f | %.1f |" % (i + 1, t["name"].replace("|", "/"), t["bucket"], t["calls"], t["total_ms"],
                                                               t["pct_window"], t["avg_us"]) for i, t in enumerate(res["top"])]
    L += ["", "pp8k prompt tok/s: untraced %s, traced %s, overhead ratio %s%s" % (
        up, tp, res.get("overhead_ratio"), " (FLAG: traced > 1.3x slower; kernel shares still usable, idle time inflated)" if res.get("overhead_flag") else "")]
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if res["verdict"] == "OK" else 5)


if __name__ == "__main__":
    main()

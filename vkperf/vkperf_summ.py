#!/usr/bin/env python3
"""vkperf_summ.py: aggregate GGML_VK_PERF_LOGGER output (llama.cpp ggml-vulkan, r14 b13171-mix-8dc11a8 format) into per-op ms and %.

Format printed by vk_perf_logger::print_timings (ggml-vulkan.cpp, to stderr, once per graph_compute at the default
GGML_VK_PERF_LOGGER_FREQUENCY=1, timings cleared after each print; doubles use the default ostream format = printf %g):

    ----------------
    Vulkan Timings:
    <name>: <count> x <avg us> us = <total us> us[ (<gflops> GFLOPS/s)]
    ...
    Total time: <sum us> us.

<name> = [FUSION_NAME ]<op>[ details]; MUL_MAT/MUL_MAT_ID: "<op>[_VEC] <wtype> m=.. n=.. k=..[ n_expert=..][ batch=..]";
FLASH_ATTN_EXT: "FLASH_ATTN_EXT dst(..),  q(d,n_tok,h,s), ...". Non-concurrent mode only (GGML_VK_PERF_LOGGER_CONCURRENT unset).

A block is a "target" (prompt ubatch) graph when its token width (max of MUL_MAT n, MUL_MAT_ID batch, FA q ne[1]) >= --min-n.
Per-prompt numbers = target-block sums / (target blocks / graphs-per-prompt).

  python vkperf_summ.py --log perf.log [--from-byte A --to-byte B] [--min-n 256] [--gpp 16] [--prompt-tokens 8192]
                        [--wall-ms W] [--top 25] [--json out.json] [--md out.md]
  python vkperf_summ.py --selftest
"""
import argparse, json, math, os, re, sys, tempfile

HDR = "Vulkan Timings:"
OP_RE = re.compile(r"^(?P<name>.*\S): (?P<cnt>\d+) x (?P<avg>[-+0-9.eE]+|inf|nan) us = (?P<tot>[-+0-9.eE]+|inf|nan) us"
                   r"(?: \((?P<gf>[-+0-9.eE]+|inf|nan) GFLOPS/s\))?\s*$")
TOT_RE = re.compile(r"^Total time: (?P<tot>[-+0-9.eE]+) us\.\s*$")
UPPER = re.compile(r"^[A-Z][A-Z0-9_]*$")
OPTOK = re.compile(r"^([A-Z][A-Z0-9_]*)(?:\(|$)")  # "SILU", "RMS_NORM(2048,512,1,1)"


def split_name(name):
    """-> (fusion or '', base op, wtype or '', detail string)."""
    t = name.split(" ")
    fusion = ""
    if len(t) >= 2 and UPPER.match(t[0]) and OPTOK.match(t[1]):
        fusion, t = t[0], t[1:]
    m = OPTOK.match(t[0])
    base = m.group(1) if m else t[0]
    wtype = t[1] if base.startswith("MUL_MAT") and len(t) > 1 else ""
    return fusion, base, wtype, " ".join(t[1:])


def bucket(base):
    if base.startswith("MUL_MAT_ID"):
        return "MUL_MAT_ID"
    if base.startswith("MUL_MAT"):
        return "MUL_MAT"
    return base


def width(name):
    _, base, _, rest = split_name(name)
    if base.startswith("MUL_MAT_ID"):
        m = re.search(r"\bbatch=(\d+)", rest)
        return int(m.group(1)) if m else 1
    if base.startswith("MUL_MAT"):
        m = re.search(r"\bn=(\d+)", rest)
        return int(m.group(1)) if m else 0
    if base == "FLASH_ATTN_EXT":
        m = re.search(r"q\(\d+,(\d+),", rest)
        return int(m.group(1)) if m else 0
    return 0


def parse(text):
    """-> (blocks, noise). block = {"ops": [(name, cnt, tot_us)], "total_us": float|None, "width": int}."""
    blocks, cur, noise = [], None, 0
    for ln in text.splitlines():
        s = ln.rstrip("\r")
        if s.strip() == HDR:
            if cur is not None:  # header without a Total line: keep what we had
                blocks.append(cur)
            cur = {"ops": [], "total_us": None}
            continue
        if cur is None:
            continue
        m = TOT_RE.match(s.strip())
        if m:
            cur["total_us"] = float(m.group("tot"))
            blocks.append(cur); cur = None
            continue
        m = OP_RE.match(s.strip())
        if m:
            cur["ops"].append((m.group("name"), int(m.group("cnt")), float(m.group("tot"))))
        elif s.strip() and s.strip() != "----------------":
            noise += 1  # interleaved log lines from other threads
    if cur is not None and cur["ops"]:
        blocks.append(cur)
    for b in blocks:
        b["width"] = max([width(n) for n, _, _ in b["ops"]] or [0])
        b["sum_us"] = sum(t for _, _, t in b["ops"])
    return blocks, noise


def summarize(text, min_n=256, gpp=16, prompt_tokens=8192, wall_ms=None, top=25):
    blocks, noise = parse(text)
    tgt = [b for b in blocks if b["width"] >= min_n]
    oth = [b for b in blocks if b["width"] < min_n]
    res = {"n_blocks": len(blocks), "n_target_blocks": len(tgt), "n_other_blocks": len(oth), "noise_lines": noise,
           "min_n": min_n, "graphs_per_prompt": gpp, "prompt_tokens": prompt_tokens,
           "widths": sorted({b["width"] for b in blocks})}
    if not tgt:
        res["status"] = "EMPTY"
        res["other_ms_total"] = round(sum(b["sum_us"] for b in oth) / 1e3, 3)
        return res
    prompts = len(tgt) / float(gpp)
    res["prompts_est"] = round(prompts, 3)
    res["prompts_whole"] = abs(prompts - round(prompts)) < 1e-9
    tot_us = sum(b["sum_us"] for b in tgt)
    printed = [b["total_us"] for b in tgt if b["total_us"] is not None]
    res["printed_total_ms"] = round(sum(printed) / 1e3, 3)
    res["parsed_total_ms"] = round(tot_us / 1e3, 3)
    # %g keeps 6 significant digits, so per-line totals can drift from "Total time" by up to ~1e-5 relative
    res["total_check_rel"] = round(abs(sum(printed) - sum(b["sum_us"] for b in tgt if b["total_us"] is not None))
                                   / max(1.0, sum(printed)), 8)
    gpu_ms_prompt = tot_us / 1e3 / prompts
    res["gpu_ms_per_prompt"] = round(gpu_ms_prompt, 3)
    res["gpu_bound_tok_s"] = round(prompt_tokens / (gpu_ms_prompt / 1e3), 1)
    if wall_ms:
        res["wall_ms_per_prompt"] = round(wall_ms, 3)
        res["gpu_over_wall"] = round(gpu_ms_prompt / wall_ms, 4)
    agg, bk, mmid, fa = {}, {}, {}, {}
    for b in tgt:
        for name, cnt, t in b["ops"]:
            a = agg.setdefault(name, [0, 0.0]); a[0] += cnt; a[1] += t
            fusion, base, wtype, rest = split_name(name)
            k = bucket(base)
            x = bk.setdefault(k, [0, 0.0]); x[0] += cnt; x[1] += t
            if k == "MUL_MAT_ID":
                key = "%s %s%s" % (base, wtype, (" [fused %s]" % fusion) if fusion else "")
                y = mmid.setdefault(key, [0, 0.0]); y[0] += cnt; y[1] += t
            if k == "FLASH_ATTN_EXT":
                y = fa.setdefault(rest, [0, 0.0]); y[0] += cnt; y[1] += t

    def rows(d, n=None):
        out = []
        for name, (cnt, t) in sorted(d.items(), key=lambda kv: -kv[1][1])[:n]:
            out.append({"name": name, "calls_per_prompt": round(cnt / prompts, 2), "ms_per_prompt": round(t / 1e3 / prompts, 3),
                        "pct": round(100.0 * t / tot_us, 2), "avg_us": round(t / cnt, 2) if cnt else None})
        return out

    res["buckets"] = rows(bk)
    res["mul_mat_id_by_type"] = rows(mmid)
    res["flash_attn_shapes"] = rows(fa)
    res["top_ops"] = rows(agg, top)
    pick = {r["name"]: r for r in res["buckets"]}
    three = {}
    for k in ("MUL_MAT_ID", "FLASH_ATTN_EXT"):
        r = pick.get(k)
        three[k] = {"ms_per_prompt": r["ms_per_prompt"] if r else 0.0, "pct": r["pct"] if r else 0.0}
    rest_ms = gpu_ms_prompt - sum(v["ms_per_prompt"] for v in three.values())
    three["REST"] = {"ms_per_prompt": round(rest_ms, 3), "pct": round(100.0 * rest_ms / gpu_ms_prompt, 2)}
    res["headline"] = three
    res["other_blocks_ms_total"] = round(sum(b["sum_us"] for b in oth) / 1e3, 3)
    res["status"] = "OK"
    return res


def to_md(res, title="Vulkan per-op profile"):
    L = ["### %s" % title, ""]
    if res.get("status") != "OK":
        L.append("status %s: %d blocks, none with token width >= %d (widths %s)" % (res.get("status"), res["n_blocks"], res["min_n"], res["widths"]))
        return "\n".join(L) + "\n"
    h = res["headline"]
    L.append("target graphs %d (%.2f prompts of %d tok, %d graphs each), other graphs %d (%.1f ms total), noise lines %d" % (
        res["n_target_blocks"], res["prompts_est"], res["prompt_tokens"], res["graphs_per_prompt"], res["n_other_blocks"],
        res["other_blocks_ms_total"], res["noise_lines"]))
    L.append("logged GPU time per prompt %.1f ms (= %.0f tok/s if GPU bound)%s" % (
        res["gpu_ms_per_prompt"], res["gpu_bound_tok_s"],
        (", wall %.1f ms, GPU/wall %.3f" % (res["wall_ms_per_prompt"], res["gpu_over_wall"])) if "wall_ms_per_prompt" in res else ""))
    L += ["", "| bucket | ms/prompt | % |", "|---|---|---|"]
    for k in ("MUL_MAT_ID", "FLASH_ATTN_EXT", "REST"):
        L.append("| %s | %.1f | %.1f |" % (k, h[k]["ms_per_prompt"], h[k]["pct"]))
    for sec, key in (("Per op bucket", "buckets"), ("MUL_MAT_ID by weight type", "mul_mat_id_by_type"),
                     ("FLASH_ATTN_EXT shapes", "flash_attn_shapes"), ("Top ops (exact names)", "top_ops")):
        L += ["", "**%s**" % sec, "", "| name | calls/prompt | ms/prompt | % | avg us |", "|---|---|---|---|---|"]
        for r in res[key]:
            L.append("| `%s` | %s | %.2f | %.2f | %s |" % (r["name"].replace("|", "/"), r["calls_per_prompt"], r["ms_per_prompt"], r["pct"], r["avg_us"]))
    return "\n".join(L) + "\n"


def read_slice(path, a=None, b=None):
    with open(path, "rb") as f:
        data = f.read()
    return data[a or 0:b if b is not None else len(data)].decode("utf-8", "replace")


# ---------------------------------------------------------------- selftest

def _g(x):
    return "%g" % x


def _block(ops):
    """ops: [(name, [times_ns])] -> text exactly as print_timings writes it (times in ns, printed /1000 as us)."""
    out = ["----------------", HDR]
    tot = 0
    for name, ts in ops:
        s = sum(ts)
        line = "%s: %d x %s us = %s us" % (name, len(ts), _g(s / len(ts) / 1000.0), _g(s / 1000.0))
        if name.split(" ")[-1].startswith("k=") or "m=" in name:
            line += " (%s GFLOPS/s)" % _g(12345.678)
        out.append(line)
        tot += s
    out.append("Total time: %s us." % _g(tot / 1000.0))
    return "\n".join(out) + "\n", tot


def selftest():
    ub = 512
    mmid = "MUL_MAT_ID nvfp4 m=1536 n=8 k=2048 n_expert=128 batch=%d" % ub
    mmid_f = "MUL_MAT_ID_MUL MUL_MAT_ID nvfp4 m=2048 n=8 k=768 n_expert=128 batch=%d" % ub
    fa = "FLASH_ATTN_EXT dst(128,32,%d,1),  q(128,%d,32,1),  k(128,8192,4,1),  v(128,8192,4,1),  m(8192,%d,1,1)" % (ub, ub, ub)
    mm = "MUL_MAT q8_0 m=4096 n=%d k=2048" % ub
    rms = "RMS_NORM_MUL RMS_NORM(2048,%d,1,1)" % ub
    silu = "SILU_MUL SILU"
    want = {"MUL_MAT_ID": 0, "FLASH_ATTN_EXT": 0, "MUL_MAT": 0, "RMS_NORM": 0, "SILU": 0}
    text = "ggml_vulkan: 0 = AMD Radeon(TM) 8060S Graphics (AMD proprietary driver) | uma: 1\nload_tensors: Vulkan0 model buffer size = 16000 MiB\n"
    gtot = 0
    for p in range(2):          # 2 prompts
        for g in range(16):     # 16 ubatch graphs each
            k = g + 1
            ops = [(mmid, [3_000_000 * k] * 24), (mmid_f, [1_500_000 * k] * 24), (fa, [700_000 * k] * 24),
                   (mm, [400_000] * 96), (rms, [12_345] * 49), (silu, [9_999] * 24)]
            blk, t = _block(ops)
            if g == 7:  # a log line from another thread lands inside the block
                i = blk.index(HDR) + len(HDR) + 1
                blk = blk[:i] + "srv  update_slots: id  0 | task 0 | prompt processing progress, n_tokens = 4096\n" + blk[i:]
            text += blk; gtot += t
            want["MUL_MAT_ID"] += (3_000_000 + 1_500_000) * k * 24
            want["FLASH_ATTN_EXT"] += 700_000 * k * 24
            want["MUL_MAT"] += 400_000 * 96
            want["RMS_NORM"] += 12_345 * 49
            want["SILU"] += 9_999 * 24
        # a decode-style graph (n=1) and a drafter graph (n=64) that must NOT count as prompt graphs
        text += _block([("MUL_MAT_ID_VEC nvfp4 m=1536 n=8 k=2048 n_expert=128", [50_000] * 24), ("MUL_MAT_VEC q8_0 m=4096 n=1 k=2048", [9_000] * 96)])[0]
        text += _block([("MUL_MAT q8_0 m=2048 n=64 k=2048", [20_000] * 10)])[0]
    # a very large single total in scientific notation (%g -> 1.23457e+06)
    big, bt = _block([("MUL_MAT q8_0 m=4096 n=%d k=2048" % ub, [1_234_567_890])])
    text += big; gtot += bt; want["MUL_MAT"] += 1_234_567_890
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "perf.log")
        open(p, "w", encoding="utf-8").write(text)
        r = summarize(read_slice(p), min_n=256, gpp=16, wall_ms=None)
    fails = []
    if r["status"] != "OK": fails.append("status %s" % r["status"])
    if r["n_target_blocks"] != 33: fails.append("target blocks %s" % r["n_target_blocks"])
    if r["n_other_blocks"] != 4: fails.append("other blocks %s" % r["n_other_blocks"])
    if r["noise_lines"] != 2: fails.append("noise %s" % r["noise_lines"])
    prompts = 33 / 16.0
    if abs(r["prompts_est"] - prompts) > 1e-3: fails.append("prompts %s" % r["prompts_est"])
    tot = sum(want.values())
    if abs(r["parsed_total_ms"] - tot / 1e6) / (tot / 1e6) > 1e-5: fails.append("total %s vs %s" % (r["parsed_total_ms"], tot / 1e6))
    if r["total_check_rel"] > 1e-5: fails.append("total check %s" % r["total_check_rel"])
    b = {x["name"]: x for x in r["buckets"]}
    for k, v in want.items():
        got = b.get(k, {}).get("ms_per_prompt", -1)
        exp = v / 1e6 / prompts
        if abs(got - exp) > max(1e-3, exp * 1e-5): fails.append("bucket %s %s vs %s" % (k, got, exp))
        pct = b.get(k, {}).get("pct", -1)
        if abs(pct - 100.0 * v / tot) > 0.01: fails.append("pct %s %s vs %s" % (k, pct, 100.0 * v / tot))
    h = r["headline"]
    if abs(h["MUL_MAT_ID"]["pct"] + h["FLASH_ATTN_EXT"]["pct"] + h["REST"]["pct"] - 100.0) > 0.05: fails.append("headline sum")
    ty = {x["name"]: x for x in r["mul_mat_id_by_type"]}
    if set(ty) != {"MUL_MAT_ID nvfp4", "MUL_MAT_ID nvfp4 [fused MUL_MAT_ID_MUL]"}: fails.append("mmid types %s" % sorted(ty))
    if r["top_ops"][0]["name"] != mmid: fails.append("top op %s" % r["top_ops"][0]["name"])
    if split_name(silu)[1] != "SILU" or split_name(rms)[0] != "RMS_NORM_MUL" or split_name(fa)[1] != "FLASH_ATTN_EXT": fails.append("split")
    if width(fa) != ub or width(mmid) != ub or width("MUL_MAT_VEC q8_0 m=4096 n=1 k=2048") != 1: fails.append("width")
    e = summarize("nothing here\n")
    if e["status"] != "EMPTY": fails.append("empty status")
    # byte slicing
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.log"); open(p, "w", encoding="utf-8").write(text)
        s2 = summarize(read_slice(p, len(text.split("Total time:")[0]) + 40), gpp=16)
        if s2["n_target_blocks"] != 32: fails.append("slice blocks %s" % s2["n_target_blocks"])
    md = to_md(r)
    if "| MUL_MAT_ID |" not in md: fails.append("md")
    print(json.dumps({"selftest": "FAIL" if fails else "PASS", "fails": fails, "headline": h, "prompts_est": r["prompts_est"]}, indent=1))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log")
    ap.add_argument("--from-byte", type=int, default=None)
    ap.add_argument("--to-byte", type=int, default=None)
    ap.add_argument("--min-n", type=int, default=256)
    ap.add_argument("--gpp", type=int, default=16, help="graphs per prompt = ceil(prompt_tokens / n_ubatch)")
    ap.add_argument("--prompt-tokens", type=int, default=8192)
    ap.add_argument("--wall-ms", type=float, default=None, help="wall ms per prompt with the logger ON (for GPU/wall)")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--title", default="Vulkan per-op profile")
    ap.add_argument("--json"); ap.add_argument("--md")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.log:
        ap.error("--log required")
    r = summarize(read_slice(a.log, a.from_byte, a.to_byte), a.min_n, a.gpp, a.prompt_tokens, a.wall_ms, a.top)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(json.dumps(r, indent=1))
    md = to_md(r, a.title)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(md)
    print(md)
    return 0 if r.get("status") == "OK" else 2


if __name__ == "__main__":
    sys.exit(main())

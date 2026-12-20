#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""cmp157.py: row 182 correction helpers (o1 r157) on top of cmp182.py.

arm_class(arm, c8, c8_aa)  one llama-perplexity arm vs C8 (no UMA, same ub 8, same binary, same KLD base):
    ERROR / FAULT   rc != 0 / a GPU fault line;   NAN  PPL or mean KLD is NaN/Inf, or same-top-p 0 (r182 U_db);
    BAD    PPL ratio > 1.02, or KLD > max(3 x KLD_C8, KLD_C8 + 0.01), or same-top-p < C8 - 2 pp (r151's UMA_WRONG bounds);
    OK     |KLD - KLD_C8| <= max(0.25 x KLD_C8, 2e-3, 3 x |KLD_C8_aa - KLD_C8|) and |same-top-p delta| <= 1 pp (r151's EQUAL);
    DRIFT  between OK and BAD.
first_nan_call(tok_tsv)   first tdump call whose output rows hold a NaN / Inf (column nnan_out, td157.diff).
nan_origin(nodes_tsv)     first dumped row with nnan > 0 in ONE arm's all-nodes dump (TD_MODE=all TD_SRCS=1):
    NAN_OP          a node is NaN while every dumped source of it is finite: that op made the NaN;
    NAN_STALE       a source is NaN that this call produced finite earlier (same name): memory changed between write and read;
    NAN_FROM_STATE  a source that is not a node of this call is already NaN (KV / recurrent state / input): an earlier call wrote it;
    NONE            no NaN in the dump (or only tensors too large for stats: see TD_MAX_MB).
CLI: cmp157.py nan_call TOK.tsv | cmp157.py nan_origin NODES.tsv
"""
import json, math, sys

from cmp182 import read_tsv


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _bad(x):
    return x is None or math.isnan(x) or math.isinf(x)


def arm_class(a, c8, aa=None):
    if not a:
        return "NOT_RUN"
    if a.get("fault"):
        return "FAULT"
    if a.get("rc"):
        return "ERROR"
    ppl, kld, stp = _f(a.get("ppl")), _f(a.get("mean_kld")), _f(a.get("same_top_p"))
    if _bad(ppl) or _bad(kld) or stp == 0.0:
        return "NAN"
    if not c8 or c8.get("rc") or _bad(_f(c8.get("ppl"))) or _bad(_f(c8.get("mean_kld"))):
        return "NOREF"
    rp, rk, rs = _f(c8["ppl"]), _f(c8["mean_kld"]), _f(c8.get("same_top_p")) or 0.0
    aad = abs(_f(aa["mean_kld"]) - rk) if aa and not _bad(_f(aa.get("mean_kld"))) else 0.0
    if ppl / rp > 1.02 or kld > max(3 * rk, rk + 0.01) or (stp is not None and stp < rs - 2):
        return "BAD"
    if abs(kld - rk) <= max(0.25 * rk, 2e-3, 3 * aad) and (stp is None or abs(stp - rs) <= 1):
        return "OK"
    return "DRIFT"


def first_nan_call(p):
    for r in read_tsv(p):
        n = r.get("nnan_out")
        if n not in (None, "", "0"):
            return {"call": int(r["call"]), "kind": r["kind"], "pos": int(r["pos"]), "nnan_out": int(n), "n_out": int(r.get("n_out") or 0)}
    return None


def nan_origin(p):
    rows = read_tsv(p)
    produced = {}  # (call, name) -> nnan of the node as written in this call
    for i, r in enumerate(rows):
        nn = r.get("nnan")
        nan = nn not in (None, "", "-", "0")
        if r["role"] == "node":
            if nan:
                srcs = [x for x in rows[max(0, i - 12):i] if x["seq"] == r["seq"] and x["role"] != "node"]
                return {"class": "NAN_OP", "call": int(r["call"]), "seq": int(r["seq"]), "name": r["name"], "op": r["op"], "type": r["type"],
                        "ne": r["ne"], "nnan": int(nn), "srcs": [(x["role"], x["name"], x["op"], x["nnan"]) for x in srcs]}
            produced[(r["call"], r["name"])] = nn
        elif nan:
            k = i
            while k < len(rows) - 1 and rows[k]["role"] != "node":
                k += 1
            info = {"call": int(r["call"]), "seq": int(r["seq"]), "role": r["role"], "name": r["name"], "op": r["op"], "type": r["type"],
                    "ne": r["ne"], "nnan": int(nn), "consumer": {"name": rows[k]["name"], "op": rows[k]["op"]}}
            info["class"] = "NAN_STALE" if (r["call"], r["name"]) in produced else "NAN_FROM_STATE"
            return info
    return {"class": "NONE", "rows": len(rows)}


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("nan_call", "nan_origin"):
        sys.exit(__doc__)
    print(json.dumps((first_nan_call if sys.argv[1] == "nan_call" else nan_origin)(sys.argv[2]), indent=1))

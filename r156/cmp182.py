#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""cmp182.py: compare two tdump182 arms (QUEUE_VERIFY row 182).

tokens(a, b)  -> first call whose greedy token / logits hash differ, max |top1| delta, decode-token match counts.
nodes(a, b)   -> first node row (call, seq order) whose bytes differ, classified:
    OP          the node differs while every dumped source is identical: that op's kernel (or its memory read) is the first
                wrong step;
    SRC_STATE   a source that is not a node of this graph (KV / recurrent-state / indexer-cache view, input) already differs:
                persistent state was corrupted by an earlier call (dump the previous call's SET_ROWS / CPY writes next);
    SRC_STALE   a source that WAS dumped as an identical node earlier in this call now reads different bytes: the memory
                changed between write and read (coherence / ordering, the managed-memory signature);
    SHAPE       the two dumps are not the same graph (row count / names differ): VOID for bisection.
CLI: cmp182.py tokens A.tsv B.tsv | cmp182.py nodes A.tsv B.tsv  (JSON on stdout)
"""
import json, sys


def read_tsv(p):
    rows = []
    with open(p, encoding="utf-8", errors="replace") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for ln in f:
            v = ln.rstrip("\n").split("\t")
            if len(v) == len(hdr):
                rows.append(dict(zip(hdr, v)))
    return rows


def tokens(pa, pb):
    a, b = read_tsv(pa), read_tsv(pb)
    res = {"calls_a": len(a), "calls_b": len(b), "first_token_diff": None, "first_logits_diff": None, "max_top1_delta": 0.0,
           "decode_a": sum(1 for r in a if r["kind"] == "d"), "decode_b": sum(1 for r in b if r["kind"] == "d"),
           "prefill_calls": sum(1 for r in a if r["kind"] == "p")}
    n = min(len(a), len(b))
    for i in range(n):
        ra, rb = a[i], b[i]
        try:
            res["max_top1_delta"] = max(res["max_top1_delta"], abs(float(ra["top1"]) - float(rb["top1"])))
        except ValueError:
            pass
        if res["first_logits_diff"] is None and ra["logits_hash"] != rb["logits_hash"]:
            res["first_logits_diff"] = {"call": int(ra["call"]), "kind": ra["kind"], "pos": int(ra["pos"]),
                                        "gap_a": float(ra["gap"]), "top1_a": float(ra["top1"]), "top1_b": float(rb["top1"])}
        if ra["token"] != rb["token"]:
            res["first_token_diff"] = {"call": int(ra["call"]), "kind": ra["kind"], "pos": int(ra["pos"]), "tok_a": int(ra["token"]),
                                       "tok_b": int(rb["token"]), "gap_a": float(ra["gap"]), "gap_b": float(rb["gap"])}
            break
    res["identical"] = res["first_logits_diff"] is None and len(a) == len(b)
    res["token_identical"] = res["first_token_diff"] is None and len(a) == len(b)
    return res


def _rel(x, y):
    try:
        x, y = float(x), float(y)
    except ValueError:
        return None
    d = abs(x - y)
    return d / max(abs(x), abs(y), 1e-30)


def nodes(pa, pb):
    a, b = read_tsv(pa), read_tsv(pb)
    res = {"rows_a": len(a), "rows_b": len(b), "first": None, "class": None, "n_diff_rows": 0}
    if not a or not b:
        res["class"] = "EMPTY"; return res
    n = min(len(a), len(b))
    seen_node_hash = {}  # (call, name) -> hash of the node as produced (arm a and arm b equal at that point)
    for i in range(n):
        ra, rb = a[i], b[i]
        if (ra["call"], ra["seq"], ra["role"], ra["op"], ra["ne"]) != (rb["call"], rb["seq"], rb["role"], rb["op"], rb["ne"]):
            res["class"] = "SHAPE"; res["first"] = {"row": i, "a": ra, "b": rb}; return res
        if ra["role"] == "node" and ra["hash"] == rb["hash"]:
            seen_node_hash[(ra["call"], ra["name"])] = ra["hash"]
        if ra["hash"] != rb["hash"]:
            res["n_diff_rows"] += 1
            if res["first"] is None:
                info = {"row": i, "call": int(ra["call"]), "seq": int(ra["seq"]), "role": ra["role"], "name": ra["name"], "op": ra["op"],
                        "type": ra["type"], "ne": ra["ne"], "sum_a": ra["sum"], "sum_b": rb["sum"], "rel_sum": _rel(ra["sum"], rb["sum"]),
                        "rel_asum": _rel(ra["asum"], rb["asum"]), "nnan_a": ra["nnan"], "nnan_b": rb["nnan"]}
                if ra["role"] == "node":
                    # sources are dumped right before their node with the same seq; they all matched, else one of them
                    # would have been the first differing row
                    info["srcs_dumped"] = sum(1 for j in range(max(0, i - 8), i) if a[j]["seq"] == ra["seq"] and a[j]["role"] != "node")
                    res["class"] = "OP"
                else:
                    key = (ra["call"], ra["name"])
                    if key in seen_node_hash:
                        info["produced_hash"] = seen_node_hash[key]
                        res["class"] = "SRC_STALE"
                    else:
                        res["class"] = "SRC_STATE"
                # the node this source feeds (the node row after its sources)
                k = i
                while k < n - 1 and a[k]["role"] != "node":
                    k += 1
                info["consumer"] = {"name": a[k]["name"], "op": a[k]["op"], "seq": int(a[k]["seq"])}
                res["first"] = info
    if len(a) != len(b) and res["first"] is None:
        res["class"] = "SHAPE"
    if res["first"] is None and res["class"] is None:
        res["class"] = "IDENTICAL"
    return res


def ops_histogram(pa, pb, limit=40):
    """op -> differing node rows, for the report (which op families diverge at all)."""
    a, b = read_tsv(pa), read_tsv(pb)
    h = {}
    for ra, rb in zip(a, b):
        if ra["role"] == "node" and ra["hash"] != rb["hash"]:
            h[ra["op"]] = h.get(ra["op"], 0) + 1
    return dict(sorted(h.items(), key=lambda kv: -kv[1])[:limit])


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("tokens", "nodes"):
        sys.exit(__doc__)
    print(json.dumps((tokens if sys.argv[1] == "tokens" else nodes)(sys.argv[2], sys.argv[3]), indent=1))

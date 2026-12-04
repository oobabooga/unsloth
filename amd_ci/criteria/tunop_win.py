"""Criteria: shipped ROCm TunableOp tables read only on the OS that measured them (studio-amd-tunableop-win).
Windows gfx1151 on the per-arch hip713 torch (torch 2.11.0+rocm7.13.0), whose validators match the Linux hip713 table.
base_shows_defect: the default arm (table read) raises "Expected iter != ops_.end()" on an F.linear.
head_is_fixed: no F.linear error in either arm, the Linux table is not read, and every output is byte-identical to
the UNSLOTH_DIFFUSION_ROCM_TUNABLEOP=0 arm of the same state."""

TITLE = "gfx1151 Windows hip713: Linux TunableOp table must not be read"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "exclusive_gpu", "multi_gpu", "linux", "discrete_gpu"]
CRASH = "Expected iter != ops_.end()"


def _arm(o, a):
    return ((o or {}).get("arms") or {}).get(a) or {}


def _errs(r):
    return [s for s in r.get("shapes", []) if s.get("error")]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for arm in ("default", "off"):
            r = _arm(o, arm)
            out.append((f"{name}/{arm}: worker ran on Windows ROCm gfx1151 hip713 torch from this checkout",
                        r.get("platform") == "win32" and str(r.get("torch", "")).startswith("2.11.0+rocm7.13")
                        and str(r.get("arch", "")).startswith("gfx1151") and bool(r.get("module_from_checkout"))
                        and not r.get("errors") and len(r.get("shapes", [])) >= 20,
                        f"{r.get('platform')} torch {r.get('torch')} {r.get('arch')} shapes {len(r.get('shapes', []))} "
                        f"errors {str(r.get('errors'))[:300]} rc {r.get('rc')}"))
    b, h = obs.get("base") or {}, obs.get("head") or {}
    out.append(("head carries the OS gate, base does not",
                bool(_arm(h, "default").get("has_table_os_gate")) and not _arm(b, "default").get("has_table_os_gate"),
                f"head {_arm(h, 'default').get('has_table_os_gate')}, base {_arm(b, 'default').get('has_table_os_gate')}"))
    out.append(("off arms never activate TunableOp", not _arm(b, "off").get("installed") and not _arm(h, "off").get("installed"),
                f"base {_arm(b, 'off').get('installed')}, head {_arm(h, 'off').get('installed')}"))
    return out


def base_shows_defect(base):
    r = _arm(base, "default")
    crash = [s for s in _errs(r) if CRASH in s["error"]]
    return (bool(r.get("installed")) and bool(crash),
            f"installed {r.get('installed')} ({'; '.join(r.get('log', []))[:200]}), {len(crash)} F.linear crash(es): "
            f"{(crash[0]['error'][:160] if crash else _errs(r)[:1])}")


def head_is_fixed(head, base=None):
    d, o = _arm(head, "default"), _arm(head, "off")
    bad = []
    if _errs(d) or _errs(o):
        bad.append(f"errors default {len(_errs(d))} off {len(_errs(o))}: {(_errs(d) or _errs(o))[0]}")
    if d.get("installed"):
        bad.append(f"a table was read: {d.get('log')}")
    od = {(s['m'], s['n'], s['k']): s.get("sha") for s in o.get("shapes", [])}
    diff = [s for s in d.get("shapes", []) if od.get((s['m'], s['n'], s['k'])) != s.get("sha") or not s.get("sha")]
    if diff or len(od) != len(d.get("shapes", [])):
        bad.append(f"{len(diff)} of {len(d.get('shapes', []))} outputs differ from =0")
    return (not bad, "; ".join(bad) if bad else
            f"no crash, no table read, {len(d.get('shapes', []))} / {len(d.get('shapes', []))} outputs byte-identical to =0")


def table(obs):
    rows = ["| state | arm | installed | shapes | errors | sha equal to own =0 arm | log |", "|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        o = obs.get(st) or {}
        off = {(s['m'], s['n'], s['k']): s.get("sha") for s in _arm(o, "off").get("shapes", [])}
        for arm in ("default", "off"):
            r = _arm(o, arm)
            same = sum(1 for s in r.get("shapes", []) if s.get("sha") and off.get((s['m'], s['n'], s['k'])) == s.get("sha"))
            rows.append(f"| {st} | {arm} | {r.get('installed')} | {len(r.get('shapes', []))} | {len(_errs(r))} | "
                        f"{same} | {'; '.join(r.get('log', []))[:160]} |")
    return "\n".join(rows)

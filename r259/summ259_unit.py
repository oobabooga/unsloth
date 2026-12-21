#!/usr/bin/env python3
"""summ259_unit.py: compare row-259 unit dumps (test_mmid_route) across arms.
Usage: summ259_unit.py ROOT    (ROOT/<variant>/<arm>_t<nth>/*.bin, arms: off, on4, on9)
       summ259_unit.py --selftest
Gates (per variant):
  G1 on4 == dense bitwise on every row of every case and thread count (route == repack's own dense gemm numerics)
  G2 on9: experts with >= 9 rows == dense bitwise, experts with <= 8 rows == off bitwise
  G3 off/on4/on9 identical across thread counts (determinism, chunking)
  G4 dense identical in every run (harness determinism)
  G5 x1 (level 1) == off bitwise on every row (level 1 is exact)
  G6 engagement: x1 engages only q8_0-activation layouts (q4_0 / iq4_nl / mxfp4 / q8_0 / q1_0) and at least one; on4 engages >= 1 q8_K layout
Also reports off vs on4 differences (gemm vs gemv accumulation): fraction of rows not bit-equal, max rel diff.
Exit 0 = all gates PASS, 1 = a gate FAILED, 2 = VOID (missing files / no repacked case)."""
import sys, os, glob, json, struct, re
import numpy as np

def load(p, dt=np.float32):
    return np.fromfile(p, dtype=dt)

def parse_case(name):
    # Q4_K_K512_N256_E16_u4_T37_bcast_unif
    parts = name.split('_')
    d = {}
    for p in parts:
        for k in ('K', 'N', 'E', 'u', 'T'):
            if p.startswith(k) and p[len(k):].isdigit():
                d[k] = int(p[len(k):])
    return d

def rows_counts(ids, n_used, T, E):
    ids = ids.reshape(T, n_used)
    cnt = np.bincount(ids.ravel(), minlength=E)
    return ids, cnt

def compare(root):
    res = {"variants": {}}
    worst = 0
    for vdir in sorted(glob.glob(os.path.join(root, '*'))):
        if not os.path.isdir(vdir):
            continue
        v = os.path.basename(vdir)
        runs = sorted(d for d in os.listdir(vdir) if os.path.isdir(os.path.join(vdir, d)))
        if not runs:
            continue
        threads = sorted({r.split('_t')[1] for r in runs if '_t' in r})
        arms = sorted({r.split('_t')[0] for r in runs if '_t' in r})
        if not {'off', 'x1', 'on4', 'on9'} <= set(arms):
            res["variants"][v] = {"verdict": "VOID", "why": f"arms {arms}"}
            worst = max(worst, 2); continue
        base = os.path.join(vdir, f"off_t{threads[0]}")
        cases = sorted(os.path.basename(p)[:-9] for p in glob.glob(os.path.join(base, '*.mmid.bin')))
        if not cases:
            res["variants"][v] = {"verdict": "VOID", "why": "no cases"}; worst = max(worst, 2); continue
        g = {"G1": 0, "G2": 0, "G3": 0, "G4": 0, "G5": 0, "G6": 0}
        per_type_off_eq_dense = {}
        rows_total = 0; off_neq_rows = 0; max_rel = 0.0; n_cmp = 0
        for c in cases:
            meta = parse_case(c)
            N, E, u, T = meta['N'], meta['E'], meta['u'], meta['T']
            ids = load(os.path.join(base, c + '.ids.bin'), np.int32)
            idm, cnt = rows_counts(ids, u, T, E)
            per_row_cnt = cnt[idm]  # [T, u]
            ref = {}
            for th in threads:
                for a in ('off', 'x1', 'on4', 'on9'):
                    d = os.path.join(vdir, f"{a}_t{th}")
                    pm = os.path.join(d, c + '.mmid.bin'); pd = os.path.join(d, c + '.dense.bin')
                    if not (os.path.exists(pm) and os.path.exists(pd)):
                        res["variants"][v] = {"verdict": "VOID", "why": f"missing {pm}"}; return res, 2
                    m = load(pm).reshape(T, u, N); dn = load(pd).reshape(T, u, N)
                    n_cmp += 1
                    if a == 'on4' and m.tobytes() != dn.tobytes():
                        g["G1"] += 1
                    if a == 'x1':
                        off_m = load(os.path.join(vdir, f"off_t{th}", c + '.mmid.bin')).reshape(T, u, N)
                        if m.tobytes() != off_m.tobytes():
                            g["G5"] += 1
                    if a == 'off' and th == threads[0]:
                        ty = c.split('_K')[0] if not c.startswith('q4_K') and not c.startswith('q2_K') else c[:4]
                        e = per_type_off_eq_dense.setdefault(ty, [0, 0]); e[0] += int(m.tobytes() == dn.tobytes()); e[1] += 1
                    if a == 'on9':
                        big = per_row_cnt >= 9
                        off_m = load(os.path.join(vdir, f"off_t{th}", c + '.mmid.bin')).reshape(T, u, N)
                        if m[big].tobytes() != dn[big].tobytes() or m[~big].tobytes() != off_m[~big].tobytes():
                            g["G2"] += 1
                    if (a, 'mmid') in ref:
                        if ref[(a, 'mmid')] != m.tobytes():
                            g["G3"] += 1
                    else:
                        ref[(a, 'mmid')] = m.tobytes()
                    if 'dense' in ref:
                        if ref['dense'] != dn.tobytes():
                            g["G4"] += 1
                    else:
                        ref['dense'] = dn.tobytes()
                    if a == 'off' and th == threads[0]:
                        on4 = load(os.path.join(vdir, f"on4_t{th}", c + '.mmid.bin')).reshape(T, u, N)
                        neq = np.any(m.view(np.uint32) != on4.view(np.uint32), axis=2)
                        rows_total += neq.size; off_neq_rows += int(neq.sum())
                        den = np.maximum(np.abs(m).max(), 1e-30)
                        max_rel = max(max_rel, float(np.abs(m - on4).max() / den))
        Q80 = {'q4_0', 'iq4_nl', 'mxfp4', 'q8_0', 'q1_0'}
        eng = {}
        for th in threads:
            for a in ('x1', 'on4'):
                p = os.path.join(vdir, f"{a}_t{th}", 'stderr.log')
                txt = open(p).read() if os.path.exists(p) else ''
                lay = set(re.findall(r'engaged: level \d, (\w+) ', txt))
                eng.setdefault(a, set()).update(lay)
                if a == 'x1' and (not lay or not lay <= Q80):
                    g["G6"] += 1
                if a == 'on4' and not (lay - Q80):
                    g["G6"] += 1
        ok = all(x == 0 for x in g.values())
        res["variants"][v] = {"verdict": "PASS" if ok else "FAIL", "cases": len(cases), "threads": threads,
                              "comparisons": n_cmp, "gate_failures": g,
                              "off_vs_on4_rows_not_bitequal": f"{off_neq_rows}/{rows_total}",
                              "off_vs_on4_max_absdiff_over_max": max_rel,
                              "off_eq_dense_cases_per_type": per_type_off_eq_dense,
                              "engaged_layouts": {k: sorted(v) for k, v in eng.items()}}
        if not ok:
            worst = max(worst, 1)
    if not res["variants"]:
        return res, 2
    return res, worst

def selftest():
    import tempfile
    rng = np.random.default_rng(0)
    def mk(root, plant=None):
        v = os.path.join(root, 'avxT')
        T, u, N, E = 20, 2, 8, 6
        name = f"Q4_K_K256_N{N}_E{E}_u{u}_T{T}_bcast_unif"
        ids = np.array([[0, 1 + t % 5] for t in range(T)], dtype=np.int32)  # expert 0: 20 rows (big), others 4 (small)
        cnt = np.bincount(ids.ravel(), minlength=E)
        dense = rng.standard_normal((T, u, N)).astype(np.float32)
        off = dense.copy(); off[0, 0, 0] += 1e-3; off[3, 1, 2] -= 1e-3  # gemv differs from dense on a big and a small row (allowed)
        big = cnt[ids] >= 9
        on9 = np.where(big[..., None], dense, off)
        arms = {'off': off, 'x1': off.copy(), 'on4': dense.copy(), 'on9': on9}
        if plant == 'G1': arms['on4'][1, 1, 1] += 1e-6
        if plant == 'G2': arms['on9'][0, 0, 0] = off[0, 0, 0]  # big expert row took the gemv value
        for th in ('1', '4'):
            for a, arr in arms.items():
                d = os.path.join(v, f"{a}_t{th}"); os.makedirs(d, exist_ok=True)
                x = arr.copy()
                if plant == 'G3' and th == '4' and a == 'on4': x[2, 0, 3] += 1e-6
                if plant == 'G5' and a == 'x1': x[0, 1, 0] += 1e-6
                x.tofile(os.path.join(d, name + '.mmid.bin'))
                lay = {'x1': 'mxfp4' if plant != 'G6' else 'q4_K', 'on4': 'q4_K'}.get(a)
                with open(os.path.join(d, 'stderr.log'), 'w') as f:
                    f.write(f"forward_mul_mat_id: GGML_CPU_REPACK_MMID_GEMM engaged: level 1, {lay} 8x8 via q8_0\n" if lay else "")
                dense.tofile(os.path.join(d, name + '.dense.bin'))
                ids.tofile(os.path.join(d, name + '.ids.bin'))
        return root
    ok = True
    for plant, want in ((None, 0), ('G1', 1), ('G2', 1), ('G3', 1), ('G5', 1), ('G6', 1)):
        with tempfile.TemporaryDirectory() as td:
            r, rc = compare(mk(td, plant))
            good = rc == want and (plant is None or r["variants"]["avxT"]["gate_failures"][plant] > 0)
            print(f"selftest plant={plant}: rc={rc} want={want} {'ok' if good else 'BAD'}")
            ok &= good
    with tempfile.TemporaryDirectory() as td:
        r, rc = compare(td); print(f"selftest empty: rc={rc} want=2 {'ok' if rc == 2 else 'BAD'}"); ok &= rc == 2
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == '__main__':
    if sys.argv[1:2] == ['--selftest']:
        sys.exit(selftest())
    r, rc = compare(sys.argv[1])
    print(json.dumps(r, indent=1))
    print("VERDICT", {0: "PASS", 1: "FAIL", 2: "VOID"}[rc])
    sys.exit(rc)

# mod.py CACHE_DIR MOD : changes the machine code of the cached kernel (text), assembles it again and puts it back, so the next run loads the changed one
import glob, re, sys, types, os
from triton.backends.amd.compiler import HIPBackend
from triton._C.libtriton import llvm; llvm.init_targets()
W = "\ts_waitcnt_depctr 0x0\n"; ALL = "\ts_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)\n"
def each(s, pick, before = "", after = ""):
    out = []
    for l in s.splitlines(True): h = pick(l); out.append((before if h else "") + l + (after if h else ""))
    return "".join(out)
op = lambda *p: (lambda l: l.strip().startswith(p) and not l.strip().startswith(("s_delay_alu", "s_waitcnt", "s_clause")))
def unclause(s): return each(s, lambda l: False).replace("\ts_clause", "\t;s_clause")
def regs(t):
    r = set()
    for k, a, b, c in re.findall(r"\b([vs])(?:\[(\d+):(\d+)\]|(\d+))", t): r |= {(k, i) for i in range(int(a or c), int(b or c) + 1)}
    return r
def undual(s):   # v_dual X :: Y -> two instructions where Y does not read what X writes (or the other way round)
    n = 0; out = []
    for l in s.splitlines(True):
        m = re.match(r"\t(v_dual_\S+) ([^,]+), (.*?) :: (v_dual_\S+) ([^,]+), (.*?)\s*(;.*)?$", l)
        if m:
            x, dx, sx, y, dy, sy, _ = m.groups(); vcc = lambda o: ", vcc_lo" if "cndmask" in o else ""
            a = f"\t{x.replace('v_dual_', 'v_')}_e32 {dx}, {sx}{vcc(x)}\n"; b = f"\t{y.replace('v_dual_', 'v_')}_e32 {dy}, {sy}{vcc(y)}\n"
            if not regs(dx) & regs(sy): out += [a, b]; n += 1; continue
            if not regs(dy) & regs(sx): out += [b, a]; n += 1; continue
        out.append(l)
    print("UNDUAL", n, "left", sum("::" in l for l in out)); return "".join(out)
vg = lambda n: lambda s: re.sub(r"(\.amdhsa_next_free_vgpr )\d+", rf"\g<1>{n}", s)
M = dict(none = lambda s: s, vgpr72 = vg(72), vgpr96 = vg(96), vgpr128 = vg(128),
    salu = lambda s: each(unclause(s), op("s_"), before = W), valu = lambda s: each(unclause(s), op("v_"), before = W), every = lambda s: each(unclause(s), op("s_", "v_", "ds_", "global_", "buffer_"), before = W),
    mem = lambda s: each(unclause(s), op("ds_", "global_", "buffer_l", "buffer_s", "s_load"), after = ALL), vmem = lambda s: each(unclause(s), op("global_", "buffer_l", "buffer_s"), before = W, after = ALL),
    undual = undual, nodelay = lambda s: "".join(l for l in s.splitlines(True) if "s_delay_alu" not in l),
    wmma = lambda s: each(s, op("v_wmma"), before = W + ALL, after = W), cu = lambda s: s.replace(".amdhsa_workgroup_processor_mode 1", ".amdhsa_workgroup_processor_mode 0"), nopref = lambda s: re.sub(r"(\.amdhsa_inst_pref_size )\d+", r"\g<1>0", s))
DBG = """	v_cmp_lt_u32_e32 vcc_lo, 0x20000, v41
	v_cmp_lt_u32_e64 s8, 0x20000, v40
	s_or_b32 vcc_lo, vcc_lo, s8
	s_mov_b32 s9, exec_lo
	s_and_b32 exec_lo, exec_lo, vcc_lo
	s_cbranch_execz .LDBG_1
	v_mov_b32_e32 v61, s2
	v_lshlrev_b32_e32 v61, 7, v61
	v_add_nc_u32_e32 v61, 0x1000000, v61
	v_mov_b32_e32 v60, s2
	v_mov_b32_e32 v59, s3
	v_mov_b32_e32 v58, s21
	v_mov_b32_e32 v57, exec_lo
%s	s_waitcnt_vscnt null, 0x0
	v_mov_b32_e32 v41, 0x20000
	v_mov_b32_e32 v40, 0
.LDBG_1:
	s_mov_b32 exec_lo, s9
""" % "".join(f"\tglobal_store_b32 v61, v{r}, s[6:7] offset:{4 * k}\n" for k, r in enumerate((40, 41, 52, 53, 54, 0, 42, 60, 59, 58, 57)))
def dbg(s):
    k = s.index("\n", s.index("\n.LBB0_16:") + 1) + 1; assert "v_lshl_add_u32 v41," in s and "s_load_b64 s[6:7], s[0:1], 0x10" in s; return s[:k] + DBG + s[k:]
def dbg0(s):   # the same, straight after the row number is computed
    m = re.search(r"\tv_lshl_add_u32 v41,.*\n", s); return s[:m.end()] + DBG.replace("s[6:7]", "s[10:11]").replace("v_cmp_lt_u32_e32 vcc", "s_load_b64 s[10:11], s[0:1], 0x10\n\ts_waitcnt lgkmcnt(0)\n\tv_cmp_lt_u32_e32 vcc", 1) + s[m.end():]
def dump(place, sg):   # every lane writes v40 v41 v52 v53 (16 bytes), lane 0 of every wave 16 scalars; then the row numbers are made harmless when they are out of range
    base = 0x1000000 + place * 0x1000000; t = f"""	s_load_b64 s[24:25], s[0:1], 0x10
	s_mov_b32 s26, exec_lo
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v57, v40
	v_mov_b32_e32 v58, v41
	v_mov_b32_e32 v59, v52
	v_mov_b32_e32 v60, v53
	v_mbcnt_lo_u32_b32 v61, -1, 0
	v_mbcnt_hi_u32_b32 v61, -1, v61
"""
    return base, t
def d2(place, sg):
    base, t = dump(place, sg); t = t.replace("\ts_load_b64 s[24:25], s[0:1], 0x10\n", "\ts_load_b64 s[24:25], s[0:1], 0x10\n"); tid = "v63"   # v63: the lane's number in the workgroup, kept from the start
    t = t.replace("	v_mbcnt_lo_u32_b32 v61, -1, 0\n	v_mbcnt_hi_u32_b32 v61, -1, v61\n", "")
    t += f"""	v_mov_b32_e32 v61, s2
	v_lshl_add_u32 v61, v61, 7, {tid}
	v_lshlrev_b32_e32 v61, 4, v61
	v_add_nc_u32_e32 v61, {hex(base)}, v61
	global_store_b128 v61, v[57:60], s[24:25]
	s_and_b32 exec_lo, exec_lo, 1
	v_mov_b32_e32 v61, s2
	v_lshlrev_b32_e32 v61, 2, v61
	v_lshrrev_b32_e32 v62, 5, {tid}
	v_add_lshl_u32 v61, v61, v62, 6
	v_add_nc_u32_e32 v61, {hex(0x3000000 + place * 0x400000)}, v61
"""
    for i, r in enumerate(sg): t += f"	v_mov_b32_e32 v57, {r}\n	global_store_b32 v61, v57, s[24:25] offset:{4 * i}\n"
    return t + """	s_waitcnt_vscnt null, 0x0
	s_mov_b32 exec_lo, s26
	v_cmp_lt_u32_e32 vcc_lo, 0x20000, v41
	v_cmp_lt_u32_e64 s27, 0x20000, v40
	s_or_b32 vcc_lo, vcc_lo, s27
	v_cndmask_b32_e64 v41, v41, 0x20000, vcc_lo
	v_cndmask_b32_e64 v40, v40, 0, vcc_lo
"""
def full(s):
    a = re.search(r"\tv_lshl_add_u32 v41,.*\n", s); s = s[:a.end()] + d2(0, ["s2", "s3", "s4", "s5", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "exec_lo"]) + s[a.end():]
    k = s.index("\n", s.index("\n.LBB0_16:") + 1) + 1; s = s[:k] + d2(1, ["s2", "s0", "s1", "s5", "s6", "s7", "s18", "s19", "s20", "s21", "s22", "s23", "exec_lo"]) + s[k:]
    b = re.search(r"\tv_and_b32_e32 v\d+, 7, v0\n|\tv_dual_mov_b32 v\d+, \S+ :: v_dual_and_b32 v\d+, 7, v0\n", s); s = s[:b.start()] + "\tv_mov_b32_e32 v63, v0\n" + s[b.start():]
    return re.sub(r"(\.amdhsa_next_free_vgpr )\d+", r"\g<1>72", s)
M.update(dbg = dbg, dbg0 = dbg0, full = full)
if __name__ == "__main__":
    import json; root = os.path.abspath(sys.argv[1]); moved = 0   # the cache's own list of files holds absolute paths: a copied folder would still load the FIRST folder's files
    for f in glob.glob(root + "/**/__grp__*", recursive = True):
        t = open(f).read(); u = re.sub(r'"/[^"]*?/(?=[A-Z0-9]{40,}/)', '"' + root + "/", t); moved += u != t; open(f, "w").write(u); assert all(p.startswith(root + "/") for p in json.loads(u)["child_paths"].values()), u
    print("MOVED", moved, flush = True)
    for f in glob.glob(sys.argv[1] + "/*/_grouped_gemm_kernel.amdgcn"):
        s = open(f).read(); t = M[sys.argv[2]](s); o = types.SimpleNamespace(arch = "gfx1151"); h = HIPBackend.make_hsaco(t, {}, o); g = f.replace(".amdgcn", ".hsaco"); was = open(g, "rb").read()
        open(g, "wb").write(h); print("MOD", sys.argv[2], "lines", s.count("\n"), "->", t.count("\n"), "same file" if h == was else "changed", len(was), len(h), flush = True)

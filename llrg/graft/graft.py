#!/usr/bin/env python3
"""Grafted test binaries: build only the test executables from an exact llama.cpp
source tree and run them against the SHIPPED release shared libs.

  python scripts/llama_regress/builders/graft.py --tag r10 \
      --src temp/winres/src/b13171-mix-fb9792b/llama.cpp-b13171-mix-fb9792b \
      --tarball temp/h2h3/dl/r10/app-b13171-mix-fb9792b-linux-x64-cuda13-older.tar.gz

Layout (all under $WORKSPACE/temp/llama_regress):
  releases/<tag>/<variant>/   unpacked full release tarball (cache key: tarball sha256)
  src/<tag>/                  build copy of the source (rsync, test-backend-ops.cpp patched)
  build/<tag>/                cmake build dir (CPU only, shared, backend DL, all CPU variants)
  graft/<tag>/                test executables (RUNPATH=$ORIGIN) + symlinks to every release lib
  graft/<tag>/manifest.json   sha256s, flags, sanity commands + outputs

Idempotent: if manifest.json's key (tarball sha, source fingerprint, flags, realshape
include sha, script version) matches and the binaries hash to the recorded sha256, nothing runs.
Python stdlib only.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import realshapes  # noqa: E402

SCRIPT_VERSION = 7
WS = os.environ.get("WORKSPACE") or os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ROOT = os.path.join(WS, "temp", "llama_regress")
NINJA = shutil.which("ninja") or os.path.join(WS, "bin", "ninja")

CORE_TARGETS = ["test-backend-ops", "test-llama-archs"]
# MoE cache / layer-major / mmid tests; built when the tree defines them
MOE_TARGETS = ["test-moe-cache-ops", "test-moe-cache-materialize", "test-moe-cache-available-memory",
               "test-mmid-multi", "test-moe-down-plan", "test-mmid-local", "test-fit-moe-cache-backoff"]

CMAKE_FLAGS = [
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=ON",
    "-DGGML_BACKEND_DL=ON",
    "-DGGML_CPU_ALL_VARIANTS=ON",
    "-DGGML_NATIVE=OFF",
    "-DGGML_CUDA=OFF",
    "-DLLAMA_CURL=OFF",
    "-DLLAMA_OPENSSL=ON",  # release was built with OpenSSL ON (BUILD_INFO); keeps llama-common ABI identical
    "-DLLAMA_BUILD_TESTS=ON",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_SERVER=OFF",
]

HOOK_MARK = "// llama_regress hook"
# shared host: every heavy process is niced and confined to a few cores (override with LLAMA_REGRESS_CPUS)
CPUS = os.environ.get("LLAMA_REGRESS_CPUS", "0-7")
THROTTLE = ["taskset", "-c", CPUS, "nice", "-n", "19"]


def sha256_file(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def log(msg):
    print(f"[graft {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, cwd=None, env=None, check=True, nice=True):
    if nice:
        cmd = THROTTLE + list(cmd)
    log("$ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd, env=env)
    if check and r.returncode != 0:
        sys.exit(f"command failed rc={r.returncode}: {' '.join(cmd)}")
    return r.returncode


def src_fingerprint(src):
    """Cheap fingerprint of the source tree: (relpath, size, mtime_ns) of every file outside .git."""
    h = hashlib.sha256()
    for dp, dns, fns in os.walk(src):
        dns[:] = sorted(d for d in dns if d not in (".git", "build"))
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            h.update(f"{os.path.relpath(p, src)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def variant_of(tarball):
    m = re.search(r"linux-x64-(.+?)\.tar\.gz$", os.path.basename(tarball))
    return m.group(1) if m else "default"


def unpack_release(tag, tarball):
    """Unpack the full release tarball once; cache keyed by its sha256."""
    variant = variant_of(tarball)
    dest = os.path.join(ROOT, "releases", tag, variant)
    stamp = os.path.join(dest, ".tarball.sha256")
    tsha = sha256_file(tarball)
    if os.path.isfile(stamp) and open(stamp).read().strip() == tsha:
        log(f"release cached: {dest}")
        return dest, tsha, variant
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    run(["tar", "-xzf", tarball, "-C", dest])
    with open(stamp, "w") as f:
        f.write(tsha + "\n")
    return dest, tsha, variant


def patch_backend_ops(text, inc_sha="none"):
    """Insert an optional include of llama_regress_cases.inc before the return of
    make_test_cases_eval() and make_test_cases_perf()."""
    out = text
    for fn, perf in (("make_test_cases_eval", 0), ("make_test_cases_perf", 1)):
        sig = f"static std::vector<std::unique_ptr<test_case>> {fn}() {{"
        i = out.find(sig)
        if i < 0:
            sys.exit(f"patch: cannot find {fn}() in test-backend-ops.cpp")
        j = out.find("\n    return test_cases;\n}", i)
        if j < 0:
            sys.exit(f"patch: cannot find end of {fn}()")
        hook = (f"\n    {HOOK_MARK} ({fn}) inc sha256 {inc_sha}\n"
                f"#if __has_include(\"llama_regress_cases.inc\")\n"
                f"#define LLAMA_REGRESS_PERF {perf}\n"
                f"#include \"llama_regress_cases.inc\"\n"
                f"#undef LLAMA_REGRESS_PERF\n"
                f"#endif\n")
        out = out[:j] + hook + out[j:]
    return out


def write_if_changed(path, data):
    if os.path.isfile(path) and open(path, encoding="utf-8").read() == data:
        return False
    with open(path, "w", encoding="utf-8") as f:
        f.write(data)
    return True


def prepare_source(tag, src, inc_text):
    dst = os.path.join(ROOT, "src", tag)
    os.makedirs(dst, exist_ok=True)
    if shutil.which("rsync"):
        run(["rsync", "-a", "--delete", "--exclude", ".git", "--exclude", "/build*",
             "--exclude", "/tests/test-backend-ops.cpp", "--exclude", "/tests/llama_regress_cases.inc",
             src.rstrip("/") + "/", dst + "/"], nice=False)
    else:   # hosts without rsync (AMD CI runners): a fresh copy, same exclusions
        keep = {os.path.join("tests", "test-backend-ops.cpp"), os.path.join("tests", "llama_regress_cases.inc")}
        for fn in os.listdir(dst):
            if fn != "tests":
                p = os.path.join(dst, fn)
                shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True,
                        ignore=lambda d, names: [n for n in names if (d == src and (n == ".git" or n.startswith("build")))
                                                 or os.path.relpath(os.path.join(d, n), src) in keep])
    orig = open(os.path.join(src, "tests", "test-backend-ops.cpp"), encoding="utf-8").read()
    # the include's sha is part of the patched file, so ninja recompiles when the cases change
    # (a __has_include target that did not exist is not in the depfile)
    inc_sha = hashlib.sha256(inc_text.encode()).hexdigest()[:16] if inc_text else "none"
    write_if_changed(os.path.join(dst, "tests", "test-backend-ops.cpp"), patch_backend_ops(orig, inc_sha))
    inc = os.path.join(dst, "tests", "llama_regress_cases.inc")
    if inc_text is None:
        if os.path.exists(inc):
            os.remove(inc)
    else:
        write_if_changed(inc, inc_text)
    return dst


def available_targets(bdir):
    out = subprocess.run([NINJA, "-C", bdir, "-t", "targets", "all"], capture_output=True, text=True).stdout
    names = set()
    for line in out.splitlines():
        name = line.split(":", 1)[0].strip()
        if name.startswith("bin/"):
            names.add(name[4:])
        else:
            names.add(name)
    return names


# CPU sanity = correctness and construction only; kernel perf timings belong on the GPU runners
# (CPU perf numbers on this shared host are noise). test mode with only the CPU backend compares
# CPU with itself, i.e. it checks that the cases construct and run without crashing.
SANITY = [
    ("backend_ops_add", ["test-backend-ops", "test", "-b", "CPU", "-o", "ADD"], 600),
    ("backend_ops_mul_mat_support", ["test-backend-ops", "support", "-b", "CPU", "-o", "MUL_MAT",
                                     "-p", r"^type_a=q4_K,type_b=f32,"], 300),
    ("llama_archs_qwen35moe", ["test-llama-archs", "-a", "^qwen35moe$", "-b", "CPU", "-s", "42"], 900),
    ("moe_cache_ops", ["test-moe-cache-ops"], 600),
]
REALSHAPE_SANITY = [
    # construction check: support mode builds every case and asks supports_op, no compute
    ("realshapes_support_mul_mat_id", ["test-backend-ops", "support", "-b", "CPU", "-o", "MUL_MAT_ID", "-p", "^rs="], 600),
    ("realshapes_support_mul_mat", ["test-backend-ops", "support", "-b", "CPU", "-o", "MUL_MAT", "-p", "^rs="], 600),
    ("realshapes_support_fa", ["test-backend-ops", "support", "-b", "CPU", "-o", "FLASH_ATTN_EXT", "-p", "^rs="], 600),
    # a few small real-shape cases through test mode (CPU vs CPU: constructs + computes, no timing)
    ("realshapes_test_mul_mat", ["test-backend-ops", "test", "-b", "CPU", "-o", "MUL_MAT",
                                 "-p", r"^rs=qwen3_5_4b\.attn_k,type_a=q8_0,.*,n=1,"], 600),
    ("realshapes_test_fa", ["test-backend-ops", "test", "-b", "CPU", "-o", "FLASH_ATTN_EXT",
                            "-p", r"^rs=qwen4_35b_a3b\.attn,.*kv=512,nb=1,.*type_K=f16"], 600),
]


def run_sanity(gdir, items):
    res = []
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    if not os.environ.get("LLAMA_REGRESS_ALLOW_GPU"):
        env["CUDA_VISIBLE_DEVICES"] = ""   # CPU-only sanity: hide every GPU (the CUDA backend then registers no device)
    tmpd = os.path.join(gdir, "tmp")   # private TMPDIR: test-llama-archs round-trips through temp_directory_path()
    os.makedirs(tmpd, exist_ok=True)
    env["TMPDIR"] = tmpd
    env["OMP_NUM_THREADS"] = "4"
    env["GGML_N_THREADS"] = "4"
    for name, cmd, tmo in items:
        exe = os.path.join(gdir, cmd[0])
        if not os.path.isfile(exe):
            res.append({"name": name, "cmd": cmd, "skipped": "binary not built"})
            continue
        t0 = time.time()
        try:
            r = subprocess.run(THROTTLE + [exe] + cmd[1:], capture_output=True, text=True,
                               timeout=tmo, env=env, cwd=gdir)
            rc, out = r.returncode, (r.stdout + r.stderr)
        except subprocess.TimeoutExpired as e:
            rc, out = "timeout", ((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
        lines = out.splitlines()
        rs_lines = [ln for ln in lines if "rs=" in ln]
        res.append({"name": name, "cmd": [exe] + cmd[1:], "rc": rc, "secs": round(time.time() - t0, 1),
                    "crashed": isinstance(rc, int) and rc < 0,
                    "n_realshape_lines": len(rs_lines),
                    "head": lines[:15], "tail": lines[-25:]})
        log(f"sanity {name}: rc={rc} ({res[-1]['secs']}s)")
    return res


def ldd_map(exe):
    r = subprocess.run(["ldd", exe], capture_output=True, text=True)
    m = {}
    for line in r.stdout.splitlines():
        if "=>" in line:
            k, v = line.split("=>", 1)
            m[k.strip()] = v.strip().split(" (")[0]
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--src", required=True, help="exact llama.cpp source tree of the release")
    ap.add_argument("--tarball", required=True, help="full release tarball (app-...-linux-x64-<variant>.tar.gz)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--realshapes", default=os.path.join(HERE, "..", "data", "realshapes.json"),
                    help="realshape case JSON; include is generated when the file exists")
    ap.add_argument("--no-realshapes", action="store_true")
    ap.add_argument("--no-sanity", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    t_start = time.time()
    src = os.path.abspath(a.src)
    tarball = os.path.abspath(a.tarball)
    gdir = os.path.join(ROOT, "graft", a.tag)
    man_path = os.path.join(gdir, "manifest.json")

    rel, tsha, variant = unpack_release(a.tag, tarball)

    inc_text, inc_info = None, None
    rs_path = os.path.abspath(a.realshapes)
    if not a.no_realshapes and os.path.isfile(rs_path):
        tb_src = open(os.path.join(src, "tests", "test-backend-ops.cpp"), encoding="utf-8").read()
        inc_text, inc_info = realshapes.emit_inc(json.load(open(rs_path)), tb_src)

    key = {
        "script_version": SCRIPT_VERSION,
        "tarball_sha256": tsha,
        "src": src,
        "src_fingerprint": src_fingerprint(src),
        "cmake_flags": CMAKE_FLAGS,
        "realshapes_inc_sha256": hashlib.sha256(inc_text.encode()).hexdigest() if inc_text else None,
    }
    key_sha = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()

    if not a.force and os.path.isfile(man_path):
        man = json.load(open(man_path))
        if man.get("key_sha256") == key_sha and all(
                os.path.isfile(os.path.join(gdir, b)) and sha256_file(os.path.join(gdir, b)) == s
                for b, s in man.get("binaries", {}).items()):
            log(f"up to date ({man_path}); {time.time() - t_start:.1f}s")
            return 0

    bsrc = prepare_source(a.tag, src, inc_text)
    bdir = os.path.join(ROOT, "build", a.tag)
    if not os.path.isfile(os.path.join(bdir, "build.ninja")):
        run(["cmake", "-S", bsrc, "-B", bdir, "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={NINJA}"] + CMAKE_FLAGS)
    have = available_targets(bdir)
    targets = [t for t in CORE_TARGETS + MOE_TARGETS if t in have]
    missing_core = [t for t in CORE_TARGETS if t not in have]
    if missing_core:
        sys.exit(f"core targets missing in {bdir}: {missing_core}")
    t_build = time.time()
    run(["cmake", "--build", bdir, "-j", str(a.jobs), "--target"] + targets)
    build_secs = time.time() - t_build

    # install: executables + symlinks to every release lib, RUNPATH=$ORIGIN, so both the
    # linked libs (libllama, libggml-base, ...) and the GGML_BACKEND_DL modules searched in the
    # executable's directory (libggml-cpu-*.so, libggml-cuda.so) are the shipped ones.
    if os.path.isdir(gdir):
        shutil.rmtree(gdir)
    os.makedirs(gdir)
    os.symlink(rel, os.path.join(gdir, "release"))
    for fn in sorted(os.listdir(rel)):
        if fn.startswith("lib") and ".so" in fn:
            os.symlink(os.path.join(rel, fn), os.path.join(gdir, fn))
    binaries = {}
    for t in targets:
        srcbin = os.path.join(bdir, "bin", t)
        dst = os.path.join(gdir, t)
        shutil.copy2(srcbin, dst)
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", dst], check=True)
        binaries[t] = sha256_file(dst)

    # ABI check: every NEEDED lib resolves into the release dir (not the build dir)
    ldd = {}
    bad = []
    for t in targets:
        m = ldd_map(os.path.join(gdir, t))
        ldd[t] = m
        for lib, path in m.items():
            if (lib.startswith("libllama") or lib.startswith("libggml") or lib.startswith("libmtmd")):
                real = os.path.realpath(path) if path and path != "not found" else path
                if not real or not real.startswith(rel):
                    bad.append((t, lib, path))
    if bad:
        log(f"WARNING libs not from release: {bad}")

    sanity = [] if a.no_sanity else run_sanity(gdir, SANITY + (REALSHAPE_SANITY if inc_text else []))

    man = {
        "tag": a.tag,
        "key_sha256": key_sha,
        "key": key,
        "variant": variant,
        "source": src,
        "build_source_copy": bsrc,
        "build_dir": bdir,
        "tarball": tarball,
        "release_dir": rel,
        "cmake_flags": CMAKE_FLAGS,
        "targets": targets,
        "targets_absent_in_tree": [t for t in CORE_TARGETS + MOE_TARGETS if t not in have],
        "binaries": binaries,
        "rpath": "$ORIGIN (release libs symlinked into this dir; release/ -> release_dir)",
        "ldd": ldd,
        "libs_not_from_release": bad,
        "realshapes": inc_info,
        "sanity": sanity,
        "build_secs": round(build_secs, 1),
        "total_secs": round(time.time() - t_start, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(man_path, "w") as f:
        json.dump(man, f, indent=1)
    log(f"wrote {man_path}; total {man['total_secs']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

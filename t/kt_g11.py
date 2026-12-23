#!/usr/bin/env python3
"""Kernel times of an 8K and a 32K prompt with the published ROCm release: rocprofv3 --kernel-trace, one table per run, and the same run without the profiler."""
import argparse, collections, csv, glob, os, re, shutil, subprocess, tarfile, traceback, urllib.request
import vks as V
REL = ("https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/app-b13171-mix-036ab38-linux-x64-rocm-gfx1151.tar.gz", "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b")
HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/"
FILES = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6", 24719106144),
         ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240)]
void = []


def rocprof(W):
    c = [shutil.which("rocprofv3")] + sorted(glob.glob("/opt/rocm*/bin/rocprofv3")); r = next((x for x in c if x and os.path.exists(x)), None)
    if r:
        return r
    try:  # the tool alone, unpacked from AMD's package server, same version as the installed runtime
        ver = next(open(f).read().strip() for f in glob.glob("/opt/rocm*/.info/version")).split("-")[0]; ost = re.search(r'VERSION_ID="([\d.]+)"', open("/etc/os-release").read())[1]
        root = os.path.join(W, "rp"); os.makedirs(root, exist_ok=True); V.log("rocm", ver, ost)
        for base in (ver, ver[:-2] if ver.endswith(".0") else ver):
            for pk in ("r/rocprofiler-sdk", "h/hsa-amd-aqlprofile", "r/rocprofiler-sdk-rocpd", "r/rocprofiler-sdk-roctx"):
                u = "https://repo.radeon.com/rocm/apt/%s/pool/main/%s/" % (base, pk)
                try:
                    ix = urllib.request.urlopen(u, timeout=60).read().decode()
                except Exception as e:  # noqa: BLE001
                    V.log("no", u, e); continue
                for deb in re.findall(r'href="([^"]*%s_amd64\.deb)"' % re.escape(ost), ix)[:1]:
                    urllib.request.urlretrieve(u + deb, os.path.join(root, deb)); subprocess.check_call(["dpkg", "-x", os.path.join(root, deb), root]); V.log("unpacked", deb)
            q = glob.glob(root + "/opt/rocm*/bin/rocprofv3")
            if q:
                return q[0]
    except Exception:  # noqa: BLE001
        V.log(traceback.format_exc()[-800:])
    return None


def table(d, name, tokens):
    k = collections.defaultdict(lambda: [0, 0]); iv = []
    for f in glob.glob(d + "/**/*kernel_trace.csv", recursive=True):
        for r in csv.DictReader(open(f, encoding="utf-8", errors="replace")):
            a, b = int(r["Start_Timestamp"]), int(r["End_Timestamp"]); n = r["Kernel_Name"]; m = re.search(r"(\w+)<(.*?)>\(", n)
            q = k[(m[1] + "<" + m[2] + ">" if m else n.split("(")[0].split()[-1])[:100]]; q[0] += b - a; q[1] += 1; iv.append((a, b))
    if not iv:
        return False
    iv.sort(); busy = 0; e = 0
    for a, b in iv:
        busy += max(0, b - max(a, e)); e = max(e, b)
    print("TRACE %s: %d tokens, first to last launch %.1f ms/1k, busy %.1f ms/1k, launches %d" % (name, tokens, (e - iv[0][0]) / 1e3 / tokens, busy / 1e3 / tokens, len(iv)))
    for n, (t, c) in sorted(k.items(), key=lambda x: -x[1][0])[:45]:
        print("%8.2f ms/1k %5.1f%% %7d n %9.1f us  %s" % (t / 1e3 / tokens, 100 * t / busy, c, t / c / 1e3, n))
    return True


def main():
    a = argparse.ArgumentParser(); a.add_argument("--work", required=True); W = a.parse_args().work; V.OUT = os.path.join(W, "out"); B = os.path.join(W, "bins")
    f = os.path.join(W, "dl", "rel.tar.gz"); ok, msg = V.fetch(REL[0], f, REL[1]); V.log(msg)
    if not ok:
        void.append("release"); return
    tarfile.open(f).extractall(B); exe = next(iter(glob.glob(B + "/**/llama-completion", recursive=True)), None)
    if not exe:
        V.log(sorted(os.path.basename(x) for x in glob.glob(B + "/**/llama-*", recursive=True))); void.append("no llama-completion"); return
    D = os.path.dirname(exe); s = open(os.path.join(D, "libggml-hip.so"), "rb").read(); V.log("release", exe, "hyper-connection fusion switch in the library:", b"GGML_HIP_HC_PROMPT_FUSE" in s)
    for p, sha, size in FILES:
        ok, msg = V.fetch(HF + p, os.path.join(W, "m", os.path.basename(p)), sha, size); V.log(msg)
        if not ok:
            void.append("model"); return
    m = os.path.join(W, "m", os.path.basename(FILES[0][0])); rp = rocprof(W); V.log("rocprofv3", rp); txt = open(os.path.join(V.HERE, "text.txt"), encoding="utf-8", errors="ignore").read()
    if not rp:
        void.append("no rocprofv3")
    for n, chars in (("8K", 34000), ("32K", 138000)):
        pf = os.path.join(W, "p%s.txt" % n); open(pf, "w", encoding="utf-8").write(txt[:chars])
        cmd = [exe, "-m", m, "-f", pf, "-n", "1", "-c", "49152", "-b", "2048", "-ub", "1024", "-fa", "on", "-ngl", "99", "--fit", "off", "--no-warmup", "-no-cnv", "--temp", "0", "-lv", "4"]
        env = V.arm_env(D, "OFF", {"GGML_HIP_HC_PROMPT_FUSE": "1", "LLAMA_QSA_COMPACT_INDEXER": "1"}); toks = 0
        for run in ("plain", "traced", "traced2"):
            if run != "plain" and not rp:
                continue
            e = dict(env); d = os.path.join(W, "tr_%s_%s" % (n, run)); c = cmd
            if run != "plain":
                c = [rp, "--kernel-trace", "--output-format", "csv", "-d", d, "-o", "run", "--"] + cmd
                e["LD_LIBRARY_PATH"] = D + ":" + os.path.join(os.path.dirname(os.path.dirname(rp)), "lib") if run == "traced" else "/opt/rocm/lib:/opt/rocm/lib/llvm/lib:" + D
            r = subprocess.run(c, capture_output=True, text=True, errors="replace", env=e, timeout=1500, stdin=subprocess.DEVNULL); o = r.stdout + r.stderr
            open(os.path.join(V.OUT, "run_%s_%s.log" % (n, run)), "w", encoding="utf-8").write(o[-60000:]); t = re.search(r"prompt eval time = +([\d.]+) ms / +(\d+) tokens.*", o); V.log(n, run, "rc", r.returncode, t[0] if t else o[-500:])
            toks = int(t[2]) if t else toks
            if run == "plain" and not t:
                void.append("%s plain run" % n)
            if run != "plain":
                ok = table(d, "%s ub 1024 (%s)" % (n, run), toks or 1); shutil.rmtree(d, ignore_errors=True)
                if ok:
                    break
                if run == "traced2":
                    void.append("%s no trace" % n)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc(); void.append("exception")
    print("void: %s" % void, flush=True)

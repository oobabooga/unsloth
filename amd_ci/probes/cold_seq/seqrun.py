"""seqrun.py BACKEND OUT [ROUNDS]: seq.py in fresh processes, first run against repeats, then the variants; prints one line per run and a table by package."""
import collections, json, os, re, subprocess as sp, sys
from pathlib import Path
B, OUT, N = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2]).resolve(), int(sys.argv[3]) if len(sys.argv) > 3 else 3
OUT.mkdir(parents = True, exist_ok = True); S = str(Path(__file__).with_name("seq.py")); (OUT / "home").mkdir(exist_ok = True)
SIDE = os.environ.get("SIDECAR") or str(OUT / "sidecar")
E = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH")}
E.update(UNSLOTH_STUDIO_HOME = str(OUT / "home"), PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8", LAZY = "bitsandbytes,gguf,xformers,xformers.ops,sklearn,timm,pandas,torchaudio", SIDECAR = SIDE)
R = []; _p = print
def print(*a): _p(*a, flush = True); R.append(" ".join(map(str, a)))
for c in ('python --version', 'powershell -NoProfile -Command "Get-MpComputerStatus | Select-Object RealTimeProtectionEnabled,AntivirusEnabled,AMRunningMode | Format-List; (Get-CimInstance Win32_Processor).Name"') if os.name == "nt" else ("lscpu | grep Model.name",):
    q = sp.run(c, shell = True, capture_output = True, text = True); print("HOST", " | ".join(x.strip() for x in (q.stdout + q.stderr).splitlines() if x.strip())[:400])
if not Path(SIDE).exists():
    q = sp.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", SIDE, "transformers==5.15.1", "huggingface_hub==1.8.0", "tiktoken"], capture_output = True, text = True)
    if q.returncode: q = sp.run(["uv", "pip", "install", "-q", "--python", sys.executable, "--no-deps", "--target", SIDE, "transformers==5.15.1", "huggingface_hub==1.8.0", "tiktoken"], capture_output = True, text = True)
    print("SIDECAR rc", q.returncode, q.stderr[-300:])
D = collections.defaultdict(list)
def go(kind, mode, tag, x = False, **env):
    q = sp.run([sys.executable, *(("-X", "importtime") if x else ()), S, B, kind, mode, str(OUT / f"files_{kind}.json")], env = {**E, **env}, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    m = re.search(r"^SEQ (.*)$", q.stdout, re.M)
    if x: (OUT / f"importtime_{kind}.txt").write_text(q.stderr, encoding = "utf-8"); table(kind, q.stderr)
    if not m: return print("FAILED", kind, tag, q.stderr[-1200:])
    j = json.loads(m[1]); print("RUN", kind, tag, json.dumps(j["parts"])); D[kind, tag].append(j)
def table(kind, err):
    n, s, st, on = collections.Counter(), collections.Counter(), [], False
    for l in err.splitlines():
        if l.startswith("MARK begin"): on = True; st = []
        m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| ( *)(\S+)", l)
        if not m or not on: continue
        d = len(m[3]) // 2; kids = []; k = m[4].split(".")[0]; n[k] += 1; s[k] += int(m[1])
        while st and st[-1][1] > d: kids.append(st.pop())
        st.append((int(m[2]), d, m[4], kids[::-1], int(m[1])))
    T, M = sum(s.values()) / 1e6, sum(n.values()); print(f"TABLE {kind}: {M} modules, {T:.2f} s under importtime, {1000 * T / max(M, 1):.2f} ms per module")
    for k, v in s.most_common(28): print(f"  {k:24s}{n[k]:5d} modules {v / 1e6:6.2f} s")
    print(f"TREE {kind} (cumulative s, 0.15 s and more)")
    def show(x, i):
        if x[0] < 150000 or i > 22: return
        print("  " * i + f"{x[0] / 1e6:.2f} {x[2]} (self {x[4] / 1e6:.2f})"); [show(y, i + 1) for y in x[3]]
    for x in st: show(x, 0)
go("klein", "record", "first"); go("worker", "record", "first")
for i in range(N):
    for k in ("klein", "worker", "qwen", "ltx") if i % 2 == 0 else ("ltx", "qwen", "worker", "klein"): go(k, "plain", "repeat")
for i in range(N):
    for m, t, env in (("serial", "read one by one", {}), ("pre", "read ahead by 16, then import", {"PRE_WAIT": "1"}), ("pre", "read ahead by 16 beside the import", {}), ("lean", "lean", {}), ("plain", "repeat2", {})): go("klein", m, t, **env)
for k in ("klein", "qwen", "ltx", "worker"): go(k, "plain", "importtime", True)
_p("SUMMARY"); 
for (k, t), v in D.items(): print(f"SUM {k:7s}{t:38s}", [next((p[1] for p in j["parts"] if p[0] == "LOAD SUM"), j["total"]) for j in v])
(OUT / "report.txt").write_text("\n".join(R), encoding = "utf-8"); _p("SEQ_DONE")

"""Windows: make the job's venv able to run Studio on gfx1151 (as diffusion_probe does), then the life parts and times.
python win_life.py BASE_CHECKOUT HEAD_CHECKOUT WORK OUT"""
import os, subprocess, sys, time
from pathlib import Path
A = Path(__file__).resolve().parent
sys.path[:0] = [str(A), str(A.parent)]
import diffusion_probe as P
base, head, work, out = map(Path, sys.argv[1:5])
work.mkdir(parents = True, exist_ok = True); out.mkdir(parents = True, exist_ok = True)
P.scrub_environment(work)
r = P.ensure_runtime("auto", P.read_host(work), base, work); P.say(f"runtime {r.get('action')} {r.get('versions')}")
bad = 0
def run(name, tree, part, home):
    global bad
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(work / home)}; (work / home).mkdir(exist_ok = True)
    lg = out / f"{name}.log"; t = time.time()
    with open(lg, "w", encoding = "utf-8") as f:
        try: rc = subprocess.run([sys.executable, str(A / "al_life.py"), str(tree), part, str(out / f"{name}.json")], env = env, stdout = f, stderr = subprocess.STDOUT, cwd = str(work), timeout = 2700).returncode
        except subprocess.TimeoutExpired: rc = 124
    bad += rc != 0
    print(f"== {name} {part} rc={rc} {time.time() - t:.0f}s", flush = True)
    for l in open(lg, encoding = "utf-8", errors = "replace"):
        if l.startswith("LIFE"): print(l.rstrip()[:420], flush = True)
# every run starts from an empty Studio home; the first one only warms the machine
run("warmup_base", base, "gap3", "cold_warmup")
n = 0
for g, order in (("3", "hbbhhb"), ("1.5", "bhhb"), ("5", "hbbh")):
    for x in order:
        n += 1
        st = "head" if x == "h" else "base"
        run(f"cold{n:02d}_gap{g}_{st}", head if x == "h" else base, f"gap{g}", f"cold_{n:02d}")
sys.exit(1 if bad else 0)

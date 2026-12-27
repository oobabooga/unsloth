"""AMD CI, Radeon 8060S: the changed Q4_1 and Q3_K tiles against the general rule, and the tile tests on the card"""
import os, sys, subprocess
from unsloth_zoo import rocm_expert_tiles as RT
if not hasattr(RT, "_GGUF_ARCHS"): print("base arm: nothing to do"); sys.exit(0)
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]; bad = 0
for n, e in (("q41", dict(TYPE = "Q4_1", FWD = "0", ROWS = "72,96,160,192", TILES = "64_32_128_4_0_1")), ("q3", dict(TYPE = "Q3_K", FWD = "0", ROWS = "10,16", TILES = "32_32_256_4_0_0"))):
    r = subprocess.run([sys.executable, "-u", H + "/cand.py"], env = dict(os.environ, **e), stdout = open(f"{O}/{n}.log", "w"), stderr = subprocess.STDOUT)
    print("==", n, r.returncode, "\n".join(l[:200] for l in open(f"{O}/{n}.log", errors = "replace").read().splitlines() if l.startswith("CA") or "rror" in l[:60]), flush = True)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", H + "/test_rocm_expert_tiles.py", H + "/test_moe_packed_fp4_lora_rounded_once.py"], capture_output = True, text = True, env = dict(os.environ, UNSLOTH_IS_PRESENT = "1")); open(O + "/tests.log", "w").write(r.stdout + r.stderr); print("== tests", r.returncode, r.stdout[-1500:], flush = True); sys.exit(r.returncode)

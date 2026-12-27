"""AMD CI, 8060S: evp.py with gguf installed beside it"""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); GG = os.path.abspath("gg_ev")
for c in ([sys.executable, "-m", "pip", "install", "-q", "--target", GG, "gguf==0.17.1", "transformers==5.18.0"], ["uv", "pip", "install", "-q", "--target", GG, "gguf==0.17.1", "transformers==5.18.0"]):
    try: r = subprocess.run(c, capture_output = True, text = True)
    except FileNotFoundError: continue
    if r.returncode == 0: break
sys.exit(subprocess.run([sys.executable, "-u", H + "/evp.py"], env = dict(os.environ, PYTHONPATH = os.environ.get("PYTHONPATH", "") + os.pathsep + GG)).returncode)

"""newlibs.py SCRIPT args...: the script on transformers 5.27.1 / trl 1.20.0 / peft 0.22.0, put into a folder of their own (packed GGUF needs transformers >= 5.18); everything else is the environment's."""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); core = next(p for p in os.environ["PYTHONPATH"].split(os.pathsep) if p.rstrip("/").endswith("core")); T = os.path.join(os.path.dirname(os.path.dirname(core.rstrip("/"))), "newlibs"); ok = os.path.join(T, "ok")
if not os.path.exists(ok):
    P = ["transformers==5.27.1", "trl==1.20.0", "peft==0.22.0", "datasets==5.2.0", "huggingface-hub==2.8.0", "tokenizers==0.23.3"]
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", T, *P], capture_output = True, text = True); print("NEWLIBS", r.returncode, r.stderr[-800:], flush = True)
    if r.returncode: sys.exit(3)
    c = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import transformers, trl, peft, datasets, huggingface_hub as h; print(transformers.__version__, trl.__version__, peft.__version__, datasets.__version__, h.__version__, transformers.__file__)", T], capture_output = True, text = True); print("NEWLIBS", c.returncode, c.stdout, c.stderr[-1500:], flush = True)
    if c.returncode: sys.exit(4)
    open(ok, "w").close()
sys.exit(subprocess.run([sys.executable, os.path.join(here, sys.argv[1]), *sys.argv[2:]], env = dict(os.environ, PYTHONPATH = T + os.pathsep + os.environ["PYTHONPATH"])).returncode)

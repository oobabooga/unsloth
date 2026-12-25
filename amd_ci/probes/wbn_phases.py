"""WBN's own 'phases' scenario on the tree under test. argv: OUT"""
import os, subprocess, sys
h = os.path.dirname(os.path.abspath(__file__)); core = os.environ["PYTHONPATH"].split(os.pathsep)[0]
env = dict(os.environ, WBN_CORE = core, WBN_WIN = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_IS_PRESENT = "1")
sys.exit(subprocess.run([sys.executable, "-u", os.path.join(h, "wbn_arm.py"), "phases", "win", sys.argv[1], "model=ibm-granite/granite-3.1-1b-a400m-instruct", "targets=q_proj,k_proj,v_proj,o_proj",
                         "steps=4", "n=8", "save=0"], env = env).returncode)

"""arms.py ARMS -- the arguments of cyc.py: installs once, then one run of the rounds per arm in the same home with the files of ov/ARM laid over Studio. Arm "probe" = base with the memory breakdown."""
import os, shutil, subprocess as sp, sys
from pathlib import Path
S = Path(__file__).resolve().parent; arms = sys.argv[1].split(","); R = sys.argv[3:]; what = R[0]; home = Path(R[R.index("--home") + 1]); out = Path(R[R.index("--out") + 1]); keep = [x for x in R[1:]]
for i, arm in enumerate(arms):
    a = list(keep); a[a.index("--out") + 1] = str(out / f"{i}_{arm}")
    if i:
        site = next(iter(home.glob("unsloth_studio/Lib/site-packages/studio/backend" if os.name == "nt" else "unsloth_studio/lib/python3*/site-packages/studio/backend")))
        name = "fix" if arm == "fix" else "base"; shutil.rmtree(site / "core/inference/__pycache__", ignore_errors = True)
        for f in (S / "ov" / name).rglob("*.py"): shutil.copy(f, site / f.relative_to(S / "ov" / name))
        print("ARM", i, arm, "files", [str(f.relative_to(S / "ov" / name)) for f in (S / "ov" / name).rglob("*.py")], flush = True)
    if arm == "probe": a += ["--probe", "1,3"]
    if arm == "warm": a[a.index("--rounds") + 1] = "1"
    env = {**os.environ, **({"MIMALLOC_ARENA_RESERVE": "0"} if arm == "env" else {})}
    print(f"\n===== ARM {i} {arm}", flush = True); print("rc", sp.run([sys.executable, "-X", "utf8", "-u", str(S / "cyc.py"), what if not i else "run", *a], env = env).returncode, flush = True)

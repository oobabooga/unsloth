# rows_win.py : the HIP C++ row kernels against float64 on this Radeon (their own GPU tests), and what the dual instruction repair does here
import importlib.util as u, os, subprocess, sys
core = os.path.dirname(os.path.dirname(u.find_spec("unsloth").origin)); print("CORE", core, "TRITON", u.find_spec("triton") is not None, flush = True)
try:
    from unsloth.kernels import hip_runtime as H; print("ARCH", H.arch(0), "COMPILER", H._compiler_version(), "FLAG", getattr(H, "affected_arch", lambda a: "no such switch")(H.arch(0)), flush = True)
except Exception as e: print("NO", type(e).__name__, str(e)[:200], flush = True)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", *(os.path.join(core, "tests", t) for t in ("test_nf4_rows_hip.py", "test_nf4_lora_rows_hip.py", "test_gguf_lora_rows_hip.py"))], capture_output = True, text = True, errors = "replace")
print("ROWS TESTS rc", r.returncode, "|", "\n".join(r.stdout.splitlines()[-12:]), r.stderr[-500:], flush = True); sys.exit(r.returncode)

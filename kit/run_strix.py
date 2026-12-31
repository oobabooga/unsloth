"""run_strix.py WORK MINUTES: checks first (Smart App Control's state, driver, signatures of our files), then the measurement under memguard.py. Changes no setting; ends without a start when a file is not signed."""
import glob, json, os, shutil, subprocess as sp, sys
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); N = sys.argv[2]; os.makedirs(W, exist_ok=True)
ps = lambda c: sp.run(["powershell", "-NoProfile", "-Command", c], capture_output=True, text=True, timeout=120).stdout.strip()
print("Smart App Control (0 off, 1 on, 2 evaluation):", ps(r"(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy').VerifiedAndReputablePolicyState"), flush=True)
print("Driver:", ps("Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + ' ' + $_.DriverVersion }"), flush=True)
bad = 0
for f in sorted(glob.glob(H + "/*.dll") + glob.glob(H + "/*.exe")):
    s = ps("(Get-AuthenticodeSignature -LiteralPath '%s').Status" % f); print(os.path.basename(f), sp.run(["certutil", "-hashfile", f, "SHA256"], capture_output=True, text=True).stdout.split()[-7:-6] or "", s, flush=True); bad += s != "Valid"
if bad or not os.path.exists(H + "/ggml-vulkan.dll"): print("STOP: a file has no valid signature or is missing, nothing was started"); sys.exit(2)
e = dict(os.environ, VK_LIB=H + "/ggml-vulkan.dll", VK_OPS=H + "/test-backend-ops.exe", VK_ARMS="arms_strix.py", VK_CARD="1", NOROC="1", PYTHONUTF8="1")
sys.exit(sp.run([sys.executable, "-X", "utf8", H + "/memguard.py", "--total", "98304", "--card", "512", "--ram", "8192", "--commit", "4096", "--log", W + "/guard.log", "--", sys.executable, "-X", "utf8", "-u", H + "/probe.py", W, N], env=e).returncode)

import os, subprocess, sys, urllib.request, zipfile
H = os.path.dirname(os.path.abspath(__file__)); T = "b13729-mix-8561dd4"
urllib.request.urlretrieve("https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-vulkan.zip" % (T, T), H + "/p.zip"); z = zipfile.ZipFile(H + "/p.zip"); n = [x for x in z.namelist() if x.endswith("ggml-vulkan.dll")][0]; open(H + "/ggml-vulkan.dll", "wb").write(z.read(n))
sys.exit(subprocess.run([sys.executable, "-X", "utf8", H + "/run_strix.py", sys.argv[1], sys.argv[2]]).returncode)

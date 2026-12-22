# usage: report.py LOGS SHA   rows.csv (test,arm,metric,value,unit) -> results.csv with the job header
import csv, os, platform, socket, subprocess, sys
LOGS, SHA = sys.argv[1], sys.argv[2]
host = socket.gethostname()
osr = dict(l.rstrip().split("=", 1) for l in open("/etc/os-release") if "=" in l)
os_s = f"{osr.get('PRETTY_NAME','Linux').strip(chr(34))} kernel {platform.release()}"
hip = open(f"{LOGS}/hip-version.txt").read().split()[0] if os.path.exists(f"{LOGS}/hip-version.txt") else "?"
gpu = f"Radeon 8060S gfx1151 (HIP {hip})"
model = "unsloth/Qwen3-30B-A3B-GGUF UD-Q4_K_XL @d5b1d57 (head predates the qwen4 tokenizer)"
with open(f"{LOGS}/results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["pr", "machine", "os", "gpu", "model", "test", "arm", "metric", "value", "unit", "sha"])
    for r in csv.reader(open(f"{LOGS}/rows.csv")):
        if len(r) == 5:
            w.writerow(["unslothai/llama.cpp#489", host, os_s, gpu, model, *r, SHA])
print(open(f"{LOGS}/results.csv").read())

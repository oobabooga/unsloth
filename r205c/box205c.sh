#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# o1 r205 row 205c (row 288b): HIP vs Vulkan decode vs host CPU quota, published r14.2 bundles, Linux.
#   bash box205c.sh WORKDIR [ASSET]     ASSET = rocm-gfx1151 (AMD CI Strix Halo, default) | rocm-gfx103X (an uncapped RDNA2 host)
# Steps: emulator calibration (CPU only) -> bundles + model (sha256 pinned) -> HIP and Vulkan servers on Studio's W6800 Qwen3.5-9B
# argv (outputs/w6800_1221: --parallel 4 -c 262144 --kv-unified --threads 1 --spec-default --reasoning off) -> quota sweep ->
# verdict. Writes WORKDIR/out/{calib.json, rows.jsonl, srv_*.log, summary205c.json, box.log}; last line '=== box205c done'.
set -u
W=$(mkdir -p "${1:?WORKDIR}" && cd "$1" && pwd); ASSET=${2:-rocm-gfx1151}; K=$(cd "$(dirname "$0")" && pwd); O=$W/out; mkdir -p $O $W/bins $W/m
exec > >(tee -a $O/box.log) 2>&1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GH_TOKEN GITHUB_TOKEN
REL=https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38
declare -A SHA=([rocm-gfx1151]=b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b
                [rocm-gfx103X]=aa54a39cc56173ecf9a628ac2a1bd85b0d35bdb21b0650a13d4147989ba09783
                [vulkan]=92d24cc46f558e7c51b5233b97bea71b9a736ba904e91cf7114f34022b48e586)
stop() { echo "STOP: $*"; echo "=== box205c done (stopped)"; exit 3; }
{ date -u; nproc; lscpu | grep -E "Model name|^CPU\(s\)"; echo "cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)"; free -g; } > $O/host.txt 2>&1
case "$(cat /sys/fs/cgroup/cpu.max 2>/dev/null)" in max*|"") ;; *) echo "WARN: this host already has a CPU quota: $(cat /sys/fs/cgroup/cpu.max); quotas above it cannot be tested";; esac
python3 -I $K/quota205.py calib $O/calib.json || stop "emulator calibration failed on this host"
for b in $ASSET vulkan; do
  f=app-b13171-mix-036ab38-linux-x64-$b.tar.gz; t=$W/dl_$b; mkdir -p $t
  curl -sSfL --retry 3 -o $t/a.tgz $REL/$f || stop "download $f"
  h=$(sha256sum $t/a.tgz | cut -d' ' -f1); [ "$h" = "${SHA[$b]}" ] || stop "sha256 mismatch $f: $h"
  tar xzf $t/a.tgz -C $t && rm $t/a.tgz; d=$(dirname "$(find $t -name llama-server -type f | head -1)"); rm -rf "${W:?}/bins/$b"; mv "$d" $W/bins/$b
  chmod +x $W/bins/$b/llama-*; LD_LIBRARY_PATH=$W/bins/$b $W/bins/$b/llama-server --list-devices > $O/devices_$b.txt 2>&1
done
grep -q -E '^\s*ROCm0' $O/devices_$ASSET.txt || stop "no ROCm0 device: $(head -5 $O/devices_$ASSET.txt | tr '\n' ' ')"
grep -q -E '^\s*Vulkan0' $O/devices_vulkan.txt || stop "no Vulkan0 device: $(head -5 $O/devices_vulkan.txt | tr '\n' ' ')"
M=$W/m/Qwen3.5-9B-UD-Q4_K_XL.gguf; SZ=5966095584; MS=6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293
[ "$(stat -c %s $M 2>/dev/null)" = $SZ ] || curl -sSfL --retry 5 -C - -o $M "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-UD-Q4_K_XL.gguf" || stop "model download"
[ "$(sha256sum $M | cut -d' ' -f1)" = $MS ] || stop "model sha256 mismatch"
python3 - "$W" "$ASSET" "$M" > $W/cfg205c.json <<'EOF'
import json, sys
W, A, M = sys.argv[1:4]
base = ["-m", M, "--parallel", "4", "-c", "262144", "-ngl", "-1", "--fit", "off", "--kv-unified", "--threads", "1", "--jinja",
        "--spec-default", "--reasoning", "off", "--ctx-checkpoints", "5", "--flash-attn", "on", "--no-context-shift", "--metrics"]
b = lambda d: "%s/bins/%s" % (W, d)
print(json.dumps({"backends": {"hip": {"server": b(A) + "/llama-server", "ld": b(A), "argv": base + ["--device", "ROCm0"], "env": {}},
                               "vk": {"server": b("vulkan") + "/llama-server", "ld": b("vulkan"), "argv": base + ["--device", "Vulkan0"], "env": {}}},
                  "quotas": [None, 3.0, 2.0, 1.5, 1.2, 1.0, 0.85, 0.7, 0.5], "rounds": 2, "port": 18705, "xcheck": 0.7}, indent=1))
EOF
python3 -I -u $K/quota205.py bench $W/cfg205c.json $O
python3 -I $K/quota205.py summ $O > $O/summary.txt 2>&1; echo "summ rc=$? $(tail -1 $O/summary.txt)"
echo "=== box205c done"

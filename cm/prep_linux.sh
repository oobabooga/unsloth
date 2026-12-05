#!/bin/bash
# prep_linux.sh: Qwen4-35B-A3B UD-Q4_K_XL (anonymous, resume until the size matches) + built bins from the build artifacts.
# Writes $AMD_CI_WORK/bins.json and $AMD_CI_WORK/out/prep.txt
set +e
W="$AMD_CI_WORK"; OUT="$W/out"; M="$W/models"; mkdir -p "$OUT" "$M" "$W/bins"
REV=85a51187d937d87d799be9a10fa30732ee31432c
HF=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REV/UD-Q4_K_XL
P="$OUT/prep.txt"
{ echo "runner ${RUNNER_NAME:-?}"; uname -a; free -m; nproc; df -h "$W" | tail -1
  cat /sys/class/drm/card*/device/mem_info_vram_total /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null
  /opt/rocm/bin/hipconfig --version 2>/dev/null; echo; } > "$P" 2>&1
dl() { # url dest size
  local rc=1 i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
    curl -fL --retry 8 --retry-delay 10 -s -S -C - -o "$2" "$1"; rc=$?
    [ "$(stat -c %s "$2" 2>/dev/null)" = "$3" ] && break
    sleep $((i * 5))
  done
  echo "download $(basename "$2") rc=$rc tries=$i size $(stat -c %s "$2" 2>/dev/null) want $3" >> "$P"
}
T0=$(date +%s)
dl $HF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" 24719106144 & p1=$!
dl $HF/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" 11520258240 & p2=$!
for t in "$W"/artifacts/*/bins_*.tar.gz; do
  [ -f "$t" ] || continue
  tar xzf "$t" -C "$W/bins"; echo "unpacked $t" >> "$P"
done
wait $p1 $p2
echo "downloads $(( $(date +%s) - T0 )) s" >> "$P"
python3 - "$W" >> "$P" <<'EOF'
import json, os, sys
w = sys.argv[1]
b = {n: os.path.join(w, "bins", n) for n in sorted(os.listdir(os.path.join(w, "bins"))) if os.path.exists(os.path.join(w, "bins", n, "llama-server"))}
json.dump(b, open(os.path.join(w, "bins.json"), "w"), indent=1)
print("bins.json", b)
EOF
for d in "$W"/bins/*/; do
  echo "devices $(basename "$d"): $(LD_LIBRARY_PATH=$d "$d/llama-server" --list-devices 2>&1 | grep -E 'ROCm0|Vulkan0' | head -2)" >> "$P"
done
cat "$P"
ok=1
for f in 00001-of-00002:24719106144 00002-of-00002:11520258240; do
  [ "$(stat -c %s "$M/Qwen4-35B-A3B-UD-Q4_K_XL-${f%%:*}.gguf" 2>/dev/null)" = "${f##*:}" ] || ok=0
done
[ $ok = 1 ] || { echo "FATAL model download incomplete"; exit 1; }
exit 0

#!/bin/bash
# linux_prep.sh MODELS BINS: fetch models (q4 q2 q36) and prebuilt bins (orocm ovk urocm uvk) into $AMD_CI_WORK; unpack built-bin artifacts.
# Writes $AMD_CI_WORK/out/prep.txt and $AMD_CI_WORK/binargs.txt (--bin NAME=DIR lines for q4run.py) and vars.txt.
set +e
MODELS=$1; BINS=$2
W="$AMD_CI_WORK"; OUT="$W/out"; M="$W/models"; mkdir -p "$OUT" "$M" "$W/bins"
REV=85a51187d937d87d799be9a10fa30732ee31432c
HF=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$REV
P="$OUT/prep.txt"
{ echo "runner ${RUNNER_NAME:-?}"; uname -a; free -m; nproc; df -h "$W" | tail -1
  cat /sys/class/drm/card*/device/mem_info_vram_total /sys/class/drm/card*/device/mem_info_gtt_total 2>/dev/null
  ls /opt/rocm/bin | grep -E 'rocprofv3|hipconfig' ; /opt/rocm/bin/hipconfig --version 2>/dev/null; echo
  ldconfig -p | grep -E 'libvulkan|libamdhip' ; ls /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>/dev/null; } > "$P" 2>&1
pids=()
dl() { # url dest size: resume until the size matches
  local rc=1 i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
    curl -fL --retry 8 --retry-delay 10 -s -S -C - -o "$2" "$1"; rc=$?
    [ "$(stat -c %s "$2" 2>/dev/null)" = "$3" ] && break
    sleep $((i * 5))
  done
  echo "download $(basename "$2") rc=$rc tries=$i size $(stat -c %s "$2" 2>/dev/null) want $3" >> "$P"
}
for m in $MODELS; do
  case $m in
    q4) dl $HF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" 24719106144 & pids+=($!)
        dl $HF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf "$M/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" 11520258240 & pids+=($!)
        echo "Q4=$M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" >> "$W/vars.txt" ;;
    q2) dl $HF/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf "$M/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" 16161538144 & pids+=($!)
        dl $HF/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf "$M/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf" 11520258240 & pids+=($!)
        echo "Q2=$M/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" >> "$W/vars.txt" ;;
    q38) dl https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q4_K_XL.gguf "$M/Qwen3.8-27B-UD-Q4_K_XL.gguf" 17659407264 & pids+=($!)
        echo "Q38=$M/Qwen3.8-27B-UD-Q4_K_XL.gguf" >> "$W/vars.txt" ;;
    q36) dl https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf "$M/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" 22853663008 & pids+=($!)
        echo "Q36=$M/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" >> "$W/vars.txt" ;;
  esac
done
echo "WIKI=$GITHUB_WORKSPACE/q4amd/wiki.test.raw" >> "$W/vars.txt"
echo "W=$W" >> "$W/vars.txt"
OT=b12966-mix-e49c75f
fetch_bin() { # name url
  local d="$W/bins/$1"; mkdir -p "$d/x"
  curl -fL --retry 5 -s -S "$2" -o "$W/bins/$1.tgz" && tar xzf "$W/bins/$1.tgz" -C "$d/x"; rm -f "$W/bins/$1.tgz"
  local exe; exe=$(find "$d/x" -name llama-bench -type f | head -1)
  if [ -n "$exe" ]; then echo "--bin=$1=$(dirname "$exe")" >> "$W/binargs.txt"; echo "bin $1 $(dirname "$exe")" >> "$P"
  else echo "bin $1 MISSING from $2" >> "$P"; fi
}
for b in $BINS; do
  case $b in
    orocm) fetch_bin orocm https://github.com/unslothai/llama.cpp/releases/download/$OT/app-$OT-linux-x64-rocm-gfx1151.tar.gz ;;
    ovk)   fetch_bin ovk https://github.com/unslothai/llama.cpp/releases/download/$OT/app-$OT-linux-x64-vulkan.tar.gz ;;
    urocm) fetch_bin urocm https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-ubuntu-rocm-10.0-x64.tar.gz ;;
    uvk)   fetch_bin uvk https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-ubuntu-vulkan-x64.tar.gz ;;
  esac
done
# built bins from the build jobs' artifacts (tarballs under $W/artifacts)
for t in "$W"/artifacts/*/bins_*.tar.gz; do
  [ -f "$t" ] || continue
  tar xzf "$t" -C "$W/bins"
done
# every built-bin artifact must carry BUILD_OK (build_linux.sh's asserts), else this step fails and nothing is measured
nbad=0
for t in "$W"/artifacts/*/bins_*.tar.gz; do
  [ -f "$t" ] || continue
  for n in $(tar tzf "$t" | cut -d/ -f1 | sort -u); do
    if [ -f "$W/bins/$n/BUILD_OK" ]; then echo "built $n: $(cat "$W/bins/$n/BUILD_OK")" >> "$P"; else echo "FATAL built bin $n has no BUILD_OK" | tee -a "$P"; nbad=$((nbad+1)); fi
  done
done
for d in "$W"/bins/*/; do
  n=$(basename "$d"); [ -x "$d/llama-bench" ] && echo "--bin=$n=${d%/}" >> "$W/binargs.txt"
done
wait "${pids[@]}"
for b in $(cut -d= -f2 "$W/binargs.txt" | sort -u); do
  dir=$(grep -m1 "^--bin=$b=" "$W/binargs.txt" | cut -d= -f3-)
  echo "version $b: $(LD_LIBRARY_PATH=$dir "$dir/llama-bench" --version 2>&1 | grep -m1 -i -E 'version|build')" >> "$P"
done
[ -n "$(grep -m1 '^--bin=ovk=' "$W/binargs.txt")" ] && LD_LIBRARY_PATH=$(grep -m1 '^--bin=ovk=' "$W/binargs.txt" | cut -d= -f3-) $(grep -m1 '^--bin=ovk=' "$W/binargs.txt" | cut -d= -f3-)/llama-server --list-devices >> "$P" 2>&1
[ -n "$(grep -m1 '^--bin=orocm=' "$W/binargs.txt")" ] && LD_LIBRARY_PATH=$(grep -m1 '^--bin=orocm=' "$W/binargs.txt" | cut -d= -f3-) $(grep -m1 '^--bin=orocm=' "$W/binargs.txt" | cut -d= -f3-)/llama-server --list-devices >> "$P" 2>&1
cat "$P"; sort -u "$W/binargs.txt"; cat "$W/vars.txt"
[ $nbad = 0 ] || { echo "FATAL $nbad built bin dir(s) failed their build asserts"; exit 1; }

#!/bin/bash
# run.sh BACKEND: llama-fit-params of the prebuilt release source (mbase) and the same + umafit.diff (mfix) on this
# unified-memory gfx1151, Qwen4-35B-A3B UD-Q2_K_XL (its 11 GB per-layer embedding table in split 2), lazy mode x load mode,
# without and with a host-memory ballast. The fit measures without reading weights (no_alloc), so the GGUFs are header-only
# sparse files of the published sizes.
set +e
BK=$1
W="$AMD_CI_WORK"; OUT="$W/out/fit_$BK"; M="$W/models"; mkdir -p "$OUT" "$M"
U=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q2_K_XL
for f in Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf:16161538144 Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf:11520258240; do
  n=${f%%:*}; sz=${f##*:}
  [ -s "$M/$n" ] || { curl -fL --retry 5 -s -S -r 0-16777215 "$U/$n" -o "$M/$n" && truncate -s "$sz" "$M/$n"; }
  ls -ls "$M/$n" | tee -a "$OUT/models.txt"
done
grep -E "MemTotal|MemAvailable" /proc/meminfo | tee "$OUT/meminfo.txt"
for b in mbase mfix; do
  [ -x "$W/bins/$b/test-fit-uma" ] && { LD_LIBRARY_PATH="$W/bins/$b" "$W/bins/$b/test-fit-uma" > "$OUT/test-fit-uma_$b.txt" 2>&1; echo "test-fit-uma $b rc=$?" | tee -a "$OUT/summary.txt"; }
done
run_matrix() {
  local tag=$1
  for b in mbase mfix; do
    for lz in off on auto; do
      for lm in none auto mmap; do
        local log="$OUT/${tag}_${b}_lz${lz}_lm${lm}.log"
        LD_LIBRARY_PATH="$W/bins/$b" timeout 600 "$W/bins/$b/llama-fit-params" -m "$M/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf" \
          -ngl 999 -fa on --parallel 4 --fit-target 0 --lazy-mode $lz --load-mode $lm -lv 5 > "$log.out" 2> "$log"
        local rc=$?
        echo "$tag $b lazy=$lz load=$lm rc=$rc fitted=[$(tr '\n' ' ' < "$log.out")] avail=$(grep MemAvailable /proc/meminfo | awk '{print int($2/1024)}')MiB" | tee -a "$OUT/summary.txt"
        grep -E "unified memory:|projected to use|context size reduced|device memory data|ROCm0|Vulkan0" "$log" | head -8 | sed 's/^/    /' >> "$OUT/summary.txt"
      done
    done
  done
}
run_matrix nob
# a host-memory ballast that leaves the GPU's reported free memory above what the host has left, as on a box where the GTT
# limit is close to the RAM size (the reporter: 112 GiB GTT on 128 GB)
python3 - "$OUT" <<'PY' &
import os, sys, time
avail = int([l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0]) * 1024
n = max(0, avail - 96 * 2**30)
b = bytearray(n)
for i in range(0, n, 4096):
    b[i] = 1
open(os.path.join(sys.argv[1], 'ballast.txt'), 'w').write(f"ballast {n >> 20} MiB\n")
open(os.path.join(sys.argv[1], 'ballast.ready'), 'w').write('1')
time.sleep(3600)
PY
BP=$!
for i in $(seq 1 600); do [ -f "$OUT/ballast.ready" ] && break; sleep 1; done
cat "$OUT/ballast.txt" | tee -a "$OUT/summary.txt"
run_matrix bal
kill $BP 2>/dev/null; wait $BP 2>/dev/null
echo done | tee -a "$OUT/summary.txt"

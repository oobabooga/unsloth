#!/bin/bash
# linux_prof.sh: rocprofv3 kernel stats for the WS2 pair (P0hip / P1hip, Qwen3.6 pp2048 at depth 32768) and the shipped ROCm bin (Qwen4 pp512, tg at depth 8192)
set +e
W="$AMD_CI_WORK"; OUT="$W/out/prof"; mkdir -p "$OUT"
RP=$(command -v rocprofv3 || ls /opt/rocm/bin/rocprofv3 2>/dev/null)
[ -n "$RP" ] || { echo "no rocprofv3" | tee "$OUT/none.txt"; exit 0; }
source <(sed 's/^/export /' "$W/vars.txt")
bindir() { grep -m1 "^--bin=$1=" "$W/binargs.txt" | cut -d= -f3-; }
prof() { # tag bin args...
  local tag=$1 b; b=$(bindir "$2"); shift 2
  [ -n "$b" ] || { echo "$tag: no bin" >> "$OUT/summary.txt"; return; }
  LD_LIBRARY_PATH="$b" timeout 1800 "$RP" --kernel-trace --stats --output-format csv -d "$OUT/$tag" -o run -- "$b/llama-bench" "$@" > "$OUT/$tag.stdout" 2> "$OUT/$tag.stderr"
  echo "$tag rc=$?" >> "$OUT/summary.txt"
}
prof ws2_P0 P0hip -m "$Q36" -ngl 99 -fa 1 -p 2048 -ub 1024 -b 2048 -n 0 -d 32768 -r 1
prof ws2_P1 P1hip -m "$Q36" -ngl 99 -fa 1 -p 2048 -ub 1024 -b 2048 -n 0 -d 32768 -r 1
prof ws2_M0 M0hip -m "$Q4" -ngl 99 -fa 1 -p 2048 -ub 1024 -b 2048 -n 0 -d 32768 -r 1
prof ws2_M1 M1hip -m "$Q4" -ngl 99 -fa 1 -p 2048 -ub 1024 -b 2048 -n 0 -d 32768 -r 1
prof ws5_orocm_pp orocm -m "$Q4" -ngl 99 -fa 1 -p 512 -n 0 -r 1
prof ws5_orocm_tg orocm -m "$Q4" -ngl 99 -fa 1 -p 0 -n 64 -d 8192 -r 1
prof ws5_int3_pp int3hip -m "$Q4" -ngl 99 -fa 1 -p 512 -n 0 -r 1
prof ws5_int3_tg int3hip -m "$Q4" -ngl 99 -fa 1 -p 0 -n 64 -d 8192 -r 1
find "$OUT" -name '*kernel_stats*.csv' | while read -r f; do echo "== $f"; head -25 "$f"; done > "$OUT/top_kernels.txt"
cat "$OUT/summary.txt"

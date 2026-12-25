#!/bin/bash
# run_kit.sh PKG(dir with libllama.so) OUT MODEL.gguf [SECONDS_PER_ARM] [NGL]
set -u; K=$(cd "$(dirname "$0")" && pwd); P=$(readlink -f "$1"); O=$2; M=$3; T=${4:-120}; NGL=${5:-99}; mkdir -p "$O"; N=$(basename "$M" .gguf); B=$O/pauseloop
export LD_LIBRARY_PATH=$P${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
[ -x "$B" ] || g++ -O2 -std=c++17 -w -I "$K/inc" "$K/pauseloop.cpp" -o "$B" "$P/libllama.so" "$P/libmtmd.so" "$P/libggml.so" "$P/libggml-base.so" -lpthread -Wl,--allow-shlib-undefined || { echo "BUILD FAILED"; exit 3; }
[ -f "$O/host.txt" ] || { echo "amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null || echo in-tree) kernel $(uname -r)"; for d in /sys/class/kfd/kfd/topology/nodes/*; do grep -q '^simd_count 0$' $d/properties 2>/dev/null || grep -E '^(simd_count|simd_per_cu|max_slots_scratch_cu|num_shader_banks|array_count|gfx_target_version|fw_version|cu_per_simd_array|max_waves_per_simd|wave_front_size) ' $d/properties 2>/dev/null | tr '\n' ' '; done; echo; cat /sys/class/drm/card*/device/vbios_version 2>/dev/null; } | tee "$O/host.txt"
run() { # name env.. -- mode gap prompt decode seconds ops
  local n=$1; shift; local e=(); while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  echo "== $(date -u +%T) $N $n ${e[*]:-}"; env "${e[@]}" timeout $((${5%.*}*3+300)) "$B" "$P" "$M" "$1" "$2" 1000000 "$3" "$4" "$NGL" "$5" ${6:-} > "$O/$N.$n.txt" 2> "$O/$N.$n.err"; local rc=$?
  cut -c1-330 "$O/$N.$n.txt"; [ $rc = 0 ] || { echo "rc $rc"; tail -5 "$O/$N.$n.err"; }; }
# third arm on gfx1201: the same package (hard links) with hipBLASLt tables that no longer choose the three bad kernel families
Q=
if grep -q 'gfx_target_version 120001' "$O/host.txt" && [ -d "$P/hipblaslt/library/gfx1201" ]; then
  Q=$P.lt; [ -d "$Q" ] || { cp -al "$P" "$Q"; for f in "$K"/lt1201/*; do rm -f "$Q/hipblaslt/library/gfx1201/$(basename "$f")"; cp "$f" "$Q/hipblaslt/library/gfx1201/"; done; echo "tables replaced: $(ls "$K/lt1201" | wc -l)"; }; fi
run_lt() { [ -z "$Q" ] || ( P=$Q; export LD_LIBRARY_PATH=$Q; run "$@" ); }
blas() { # name mode env..: the BLAS kernels that start
  local n=$1 m=$2; shift 2; echo "== BLAS kernels: $n"; env "$@" AMD_LOG_LEVEL=5 timeout 600 "$B" "$P" "$M" $m 0 1 512 1 "$NGL" 100 2>&1 >/dev/null | python3 -I "$K/logkernels.py" "$O/$N.started_$n.txt" | grep BLAS; }
echo "== kernels of one prompt and 3 tokens"
AMD_LOG_LEVEL=5 timeout 600 "$B" "$P" "$M" whole 0 1 512 3 "$NGL" 100 2>&1 >/dev/null | python3 -I "$K/logkernels.py" "$O/$N.started.txt" | tee "$O/$N.kernels.txt"
echo "== self test, one planted bit (must count 1)"; PLANT=1 timeout 600 "$B" "$P" "$M" ops 0 5 64 1 "$NGL" 60 MUL_MAT 2>/dev/null | grep -E '^RES|first_wrong [1-9]|wrong 1 of' | sed 's/^RESULT/PLANTED/' | cut -c1-200
MM=MUL_MAT,MUL_MAT_ID; OFF=ROCBLAS_USE_HIPBLASLT=0
if [ -n "${MMPROJ:-}" ] && [ -f "$MMPROJ" ]; then export MMPROJ   # picture encoder
  blas pic picwhole A=1; blas pic_off picwhole $OFF; [ -z "$Q" ] || ( P=$Q; export LD_LIBRARY_PATH=$Q; blas pic_lt picwhole A=1 )
  run pic_matmul_pause -- picops 5000 512 1 $T MUL_MAT; run pic_matmul_pause_off $OFF -- picops 5000 512 1 $T MUL_MAT; run_lt pic_matmul_pause_lt -- picops 5000 512 1 $T MUL_MAT
  run pic_pause -- picwhole 5000 512 1 $T; run pic_nopause -- picwhole 0 512 1 $((T/2)); run pic_nopause_off $OFF -- picwhole 0 512 1 $((T/2)); run_lt pic_nopause_lt -- picwhole 0 512 1 $((T/2))
fi
case $N in
*BF16*|*F16*)   # 16-bit weights: prompts go through rocBLAS / hipBLASLt
  blas off whole $OFF; [ -z "$Q" ] || ( P=$Q; export LD_LIBRARY_PATH=$Q; blas lt whole A=1 )
  run mm_pause -- ops 5000 512 1 $((T*2)) $MM; run mm_pause_off $OFF -- ops 5000 512 1 $((T*2)) $MM; run_lt mm_pause_lt -- ops 5000 512 1 $((T*2)) $MM
  run whole_pause -- whole 5000 512 2 $T; run mm_nopause -- ops 0 512 1 $((T/2)) $MM
  for e in A=1 $OFF ${Q:+LT=1} ${Q:+LT=1} $OFF A=1; do echo "== speed $e"; D=$P; [ $e != LT=1 ] || D=$Q; env $e LD_LIBRARY_PATH=$D timeout 400 "$D/llama-bench" -m "$M" -ngl "$NGL" -p 512 -n 32 -r 5 -o jsonl 2>/dev/null | python3 -c 'import json,sys; [print("SPEED", d["n_prompt"], d["n_gen"], round(d["avg_ts"],1), "+-", round(d["stddev_ts"],1)) for d in map(json.loads, sys.stdin)]'; done
  echo "== $(date -u +%T) $N done"; exit 0;;
esac
case $N in *Qwen4*)   # with the prompt kernels Studio switches on for Qwen4
  export GGML_HIP_HC_PROMPT_FUSE=1 GGML_HIP_MOE_FFN_WMMA=1 GGML_HIP_GDN_CHUNK16=1 GGML_HIP_LI_WMMA=1 GGML_HIP_MM_F32_WMMA=1 GGML_HIP_HC_UPMIX=1 GGML_HIP_FA_256_GROUP=1
  AMD_LOG_LEVEL=5 timeout 600 "$B" "$P" "$M" whole 0 1 512 1 "$NGL" 100 2>&1 >/dev/null | python3 -I "$K/logkernels.py" "$O/$N.started_studio.txt" | head -3
  run whole_pause -- whole 5000 512 1 $((T*3)); run whole_nopause -- whole 0 512 1 $T; run fa_pause -- ops 5000 512 1 $T FLASH_ATTN_EXT; echo "== $(date -u +%T) $N done"; exit 0;;
esac
run mm_pause -- ops 5000 512 1 $((T*2)) $MM
run fa_pause -- ops 5000 512 2 $T FLASH_ATTN_EXT
run whole_pause -- whole 5000 512 16 $T
run whole_nopause -- whole 0 512 16 $((T/2))
run mm_nopause -- ops 0 512 2 $((T/2)) $MM
case $N in Qwen3-0.6B-Q4*) A=$((T*7));; *) A=$((T*2));; esac; run all_pause -- all 5000 512 1 $A
[ "${REPLIES:-1}" = 0 ] || timeout 900 python3 -I "$K/replies.py" "$P/llama-server" "$M" ${REPLY_N:-200} 18471 "$O/$N.replies" | tee "$O/$N.replies.txt"
echo "== $(date -u +%T) $N done"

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
echo "== kernels of one prompt and 3 tokens"
AMD_LOG_LEVEL=5 timeout 600 "$B" "$P" "$M" whole 0 1 512 3 "$NGL" 100 2>&1 >/dev/null | python3 -I "$K/logkernels.py" | tee "$O/$N.kernels.txt"
F=FLASH_ATTN_EXT; case $N in *BF16*|*F16*) F=MUL_MAT;; esac   # 16-bit weights: the matrix multiplications go through rocBLAS / hipBLASLt
run whole_pause -- whole 5000 512 16 $T
run whole_nopause -- whole 0 512 16 $((T/2))
run fa_pause -- ops 5000 512 4 $T $F
run fa_nopause -- ops 0 512 4 $((T/2)) $F
run fa_pause_noreclaim HSA_NO_SCRATCH_RECLAIM=1 -- ops 5000 512 4 $T $F
run fa_pause_alwaysreclaim HSA_SCRATCH_SINGLE_LIMIT=65536 -- ops 5000 512 4 $T $F
case $N in *BF16*|*F16*) run fa_pause_nohipblaslt ROCBLAS_USE_HIPBLASLT=0 -- ops 5000 512 4 $T $F;; esac
run all_pause -- all 5000 512 2 $((T*2))
if [ -n "${MMPROJ:-}" ] && [ -f "$MMPROJ" ]; then export MMPROJ   # picture encoder
  echo "== kernels of three pictures"; AMD_LOG_LEVEL=5 timeout 600 "$B" "$P" "$M" picwhole 0 1 512 1 "$NGL" 100 2>&1 >/dev/null | python3 -I "$K/logkernels.py" | tee "$O/$N.pickernels.txt"
  run pic_pause -- picwhole 5000 512 1 $T; run pic_nopause -- picwhole 0 512 1 $T
  run pic_matmul_pause -- picops 5000 512 1 $T MUL_MAT; run pic_matmul_pause_nohipblaslt ROCBLAS_USE_HIPBLASLT=0 -- picops 5000 512 1 $((T/2)) MUL_MAT
fi
[ "${REPLIES:-1}" = 0 ] || timeout 900 python3 -I "$K/replies.py" "$P/llama-server" "$M" ${REPLY_N:-200} 18471 "$O/$N.replies" | tee "$O/$N.replies.txt"
echo "== $(date -u +%T) $N done"

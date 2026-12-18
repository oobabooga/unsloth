#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# run.sh (AMD CI gfx1151 GPU job). HIP: prompt GEMM microbench (test-mmq-amd) per runtime arm (GGML_HIP_MMQ_PREBIAS / GGML_HIP_MMQ_PIPE)
# with an A/A repeat, MUL_MAT / MUL_MAT_ID op tests for the old and the new default. Vulkan (RADV) no-regression leg for the direct512
# CM1 pin: FLASH_ATTN_EXT op tests with GGML_VK_FA_DIRECT_512 unset (default on) and =0, marker counts, Gemma-4-26B UD-Q4_K_XL
# llama-bench pp8192 @ d16384 unset / =0 / =0 / unset, marker counts.
set +e
W="$AMD_CI_WORK"; O="$W/out"; RR="$W/rocm"; ROCM_VER=10.3.0a20261128; mkdir -p "$O" "$RR" "$W/bins" "$W/m"
GM="$W/m/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
( curl -fL --retry 5 -s -S -o "$GM" "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"; echo "gemma curl rc=$?" > "$O/gemma_dl.txt" ) &
DL=$!
tar -xzf "$W/art/gm_bins.tar.gz" -C "$W/bins" || echo "no HIP bins"
tar -xzf "$W/art/vk_bins.tar.gz" -C "$W/bins" || echo "no VK bins"
( curl -sfL --retry 3 "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-$ROCM_VER.tar.gz" | tar -xzf - -C "$RR" --strip-components=1 )
export TEST_MMQ_AMD_PEAK=59.4 TEST_MMQ_AMD_REPS=20
B="$W/bins/pack_v0"
run() { local tag=$1; shift; [ -x "$B/test-mmq-amd" ] || { echo "$tag: no bins"; return; }
  env "$@" LD_LIBRARY_PATH="$B:$RR/lib:$RR/lib64" "$B/test-mmq-amd" > "$O/$tag.txt" 2>&1; echo "$tag: $(grep -c '^case' "$O/$tag.txt") cases"; }
for rep in "" _aa; do
  run orig$rep GGML_HIP_MMQ_PREBIAS=0 GGML_HIP_MMQ_PIPE=0; run pb$rep GGML_HIP_MMQ_PREBIAS=1 GGML_HIP_MMQ_PIPE=0; run pipe$rep GGML_HIP_MMQ_PREBIAS=1 GGML_HIP_MMQ_PIPE=1
done
grep -h "ggml_cuda: MMQ" "$O"/pipe.txt "$O"/orig.txt | sort | uniq -c
for arm in orig pipe; do
  [ $arm = orig ] && E="GGML_HIP_MMQ_PREBIAS=0 GGML_HIP_MMQ_PIPE=0" || E="GGML_HIP_MMQ_PREBIAS=1 GGML_HIP_MMQ_PIPE=1"
  for op in MUL_MAT MUL_MAT_ID; do
    env $E LD_LIBRARY_PATH="$B:$RR/lib:$RR/lib64" timeout 2400 "$B/test-backend-ops" test -o $op -b ROCm0 > "$O/tbo_${op}_$arm.log" 2>&1
    echo "$op $arm: $(grep -E 'tests passed' "$O/tbo_${op}_$arm.log" | tail -1) FAIL lines $(grep -c FAIL "$O/tbo_${op}_$arm.log")"
  done
done
echo "=== HIP DONE ==="
V="$W/bins/pack_vk"; export LD_LIBRARY_PATH="$V"
if [ -x "$V/test-backend-ops" ]; then
  "$V/test-backend-ops" -b Vulkan0 2>&1 | grep -m3 -i "ggml_vulkan: 0 =\|driver" | tee "$O/vk_device.txt"
  for arm in unset 0; do
    [ $arm = unset ] && E="X=1" || E="GGML_VK_FA_DIRECT_512=0"
    env $E timeout 2400 "$V/test-backend-ops" test -b Vulkan0 -o FLASH_ATTN_EXT > "$O/vk_fa_$arm.log" 2>&1
    echo "vk FLASH_ATTN_EXT $arm: $(grep -E 'tests passed' "$O/vk_fa_$arm.log" | tail -1) FAIL $(grep -c FAIL "$O/vk_fa_$arm.log") marker $(grep -c 'selected direct512' "$O/vk_fa_$arm.log")"
  done
  wait $DL; cat "$O/gemma_dl.txt"; echo "gemma sha $(sha256sum "$GM" | cut -c1-64) (want ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c)"
  i=0; for arm in unset 0 0 unset; do i=$((i+1))
    [ $arm = unset ] && E="X=1" || E="GGML_VK_FA_DIRECT_512=0"
    env $E timeout 1500 "$V/llama-bench" -m "$GM" -ngl 99 -fa 1 -ctk f16 -ctv f16 -b 2048 -ub 512 -p 8192 -d 16384 -n 0 -r 3 -o csv > "$O/vk_bench_${i}_$arm.csv" 2> "$O/vk_bench_${i}_$arm.err"
    echo "vk bench $i $arm rc=$? marker $(grep -c 'selected direct512' "$O/vk_bench_${i}_$arm.err") $(tail -1 "$O/vk_bench_${i}_$arm.csv" | awk -F, '{print $(NF-1)","$NF}')"
  done
else echo "no VK bins"; fi
echo "=== RUN DONE ==="

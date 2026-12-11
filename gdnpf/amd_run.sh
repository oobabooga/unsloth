#!/bin/bash
# amd_run.sh: gfx1151 (ROCm). base = b13146 + round-9 pins (base.diff), pin = base + pin.diff, kill = pin with GGML_CUDA_SSM_CONV_FUSE_PREFILL=0.
# Phases: build | test | bench
set +e
W="$AMD_CI_WORK"; O="$W/out"; Q="$GITHUB_WORKSPACE/gdnpf"; S="$W/src"; B="$W/bins"; mkdir -p "$O" "$B" "$W/m"
log() { echo "[$(date +%T)] $*" | tee -a "$O/run.txt"; }
export HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH"
Q36="$W/m/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"; Q4="$W/m/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
case "$1" in
build)
  ( cd "$W/m" && for f in "unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
      "unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" \
      "unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"; do
      d="${f#*/resolve/*/}"; mkdir -p "$(dirname "$d")"; curl -fL --retry 8 --retry-delay 10 -s -S -o "$d" "https://huggingface.co/$f" || echo "FAILED $f"; done > "$O/curl.log" 2>&1; echo "dl rc=$?" >> "$O/curl.log" ) &
  CP=$!
  { echo "runner ${RUNNER_NAME:-?}"; nproc; free -g; hipconfig --version; echo; } > "$O/diag.txt" 2>&1
  git -C "$S" init -q; git -C "$S" remote add up https://github.com/ggml-org/llama.cpp
  git -C "$S" fetch -q --depth 1 up ade310008647ae40fd48287d0eab6563c061fc31 || { log "FATAL fetch"; exit 1; }
  git -C "$S" checkout -q --detach FETCH_HEAD
  git -C "$S" apply --whitespace=nowarn "$Q/base.diff" || { log "FATAL base.diff"; exit 1; }
  log "base.diff applied sha256 $(sha256sum "$Q/base.diff" | cut -c1-16)"
  cmake -S "$S" -B "$S/bh" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=OFF \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_EXE_LINKER_FLAGS=-no-pie -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DCMAKE_HIP_COMPILER="$HIPCXX" -DCMAKE_PREFIX_PATH=/opt/rocm > "$O/configure.log" 2>&1 || { tail -40 "$O/configure.log"; log "FATAL configure"; exit 1; }
  T="llama-bench llama-completion test-backend-ops"
  t=$SECONDS; cmake --build "$S/bh" --target $T -j "$(nproc)" > "$O/build_base.log" 2>&1 || { grep -E "error|FAILED" "$O/build_base.log" | head -30; log "FATAL base build"; exit 1; }
  mkdir -p "$B/base" && for x in $T; do cp "$S/bh/bin/$x" "$B/base/"; done; log "base built $((SECONDS-t)) s"
  git -C "$S" apply --whitespace=nowarn "$Q/pin.diff" || { log "FATAL pin.diff"; exit 1; }
  t=$SECONDS; cmake --build "$S/bh" --target $T -j "$(nproc)" > "$O/build_pin.log" 2>&1 || { grep -E "error|FAILED" "$O/build_pin.log" | head -30; log "FATAL pin build"; exit 1; }
  mkdir -p "$B/pin" && for x in $T; do cp "$S/bh/bin/$x" "$B/pin/"; done; log "pin built $((SECONDS-t)) s ($(grep -c ssm_conv_fuse_prefill "$S/ggml/src/ggml-cuda/fusion.cu") markers)"
  wait $CP; cat "$O/curl.log"; ls -la "$W/m" "$W/m/UD-Q4_K_XL" | tee -a "$O/run.txt"
  ;;
test)
  for a in base pin kill; do
    X="$B/$a"; E=""; [ $a = kill ] && { X="$B/pin"; E="GGML_CUDA_SSM_CONV_FUSE_PREFILL=0"; }
    for op in SSM_CONV SSM_CONV_STATE; do env $E "$X/test-backend-ops" test -b ROCm0 -o $op > "$O/tbo_${a}_$op.txt" 2>&1
      echo "$a $op rc=$? $(grep -E 'tests passed' "$O/tbo_${a}_$op.txt" | tail -1)" | tee -a "$O/tbo_summary.txt"; done
  done
  ;;
bench)
  arm() { case $1 in base|base2) echo "$B/base|";; pin) echo "$B/pin|";; kill) echo "$B/pin|GGML_CUDA_SSM_CONV_FUSE_PREFILL=0";; esac; }
  ORD=("base pin kill base2" "kill base2 base pin" "pin base base2 kill")
  for r in 0 1 2; do
    for a in ${ORD[$r]}; do
      IFS='|' read X E <<< "$(arm $a)"
      for mdl in q4 q36; do
        M=$Q4; [ $mdl = q36 ] && M=$Q36; [ -s "$M" ] || continue
        env $E "$X/llama-bench" -m "$M" -ngl 99 -fa 1 -b 8192 -ub 2048 -p 512,2048,8192 -n 128 -r 3 -o jsonl 2>> "$O/bench_err.log" \
          | sed "s/^{/{\"arm\":\"$a\",\"round\":$r,\"model\":\"$mdl\",/" >> "$O/bench.jsonl"
        env $E "$X/llama-bench" -m "$M" -ngl 99 -fa 1 -b 2048 -ub 512 -p 2048 -n 0 -r 3 -o jsonl 2>> "$O/bench_err.log" \
          | sed "s/^{/{\"arm\":\"$a\",\"round\":$r,\"model\":\"$mdl\",/" >> "$O/bench.jsonl"
      done
      log "round $r $a done"
    done
  done
  ;;
text)
  arm() { case $1 in base|base2) echo "$B/base|";; pin) echo "$B/pin|";; kill) echo "$B/pin|GGML_CUDA_SSM_CONV_FUSE_PREFILL=0";; esac; }
  for a in base pin kill base2; do
    IFS='|' read X E <<< "$(arm $a)"
    for mdl in q4 q36; do
      M=$Q4; [ $mdl = q36 ] && M=$Q36; [ -s "$M" ] || continue
      env $E "$X/llama-completion" -m "$M" -ngl 99 -fa on -c 8192 -b 2048 -ub 2048 -f "$Q/prompt.txt" -n 128 --temp 0 --top-k 1 -s 1 -no-cnv --no-display-prompt \
        > "$O/text_${a}_$mdl.txt" 2> "$O/text_${a}_$mdl.err"
      echo "$a $mdl $(md5sum < "$O/text_${a}_$mdl.txt" | cut -c1-32) bytes=$(wc -c < "$O/text_${a}_$mdl.txt")" | tee -a "$O/text_md5.txt"
    done
  done
  ;;
esac

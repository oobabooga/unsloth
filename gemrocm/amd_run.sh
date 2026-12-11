#!/bin/bash
# amd_run.sh PHASE: gfx1151 (ROCm). base = ggml-org b13146 + the round-9 pin set (base.diff, = release b13146-mix-b2e591c
# source), pin = base + pin.diff (Gemma 4 one-token QKV and attention-tail fusions), kill = pin with both switches 0.
# Phases: build | correct | bench | server
set +e
W="$AMD_CI_WORK"; O="$W/out"; Q="$GITHUB_WORKSPACE/gemrocm"; S="$W/src"; B="$W/bins"; mkdir -p "$O" "$B" "$W/m"
log() { echo "[$(date +%T)] $*" | tee -a "$O/run.txt"; }
export HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH"
G="$W/m/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"; GM="$W/m/mtp-gemma-4-26B-A4B-it.gguf"; QW="$W/m/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
KILL="GGML_CUDA_FUSE_GEMMA4_QKV=0 GGML_CUDA_FUSE_GEMMA4_TAIL=0"
armenv() { case $1 in base|base2) echo "base|";; pin) echo "pin|";; kill) echo "pin|$KILL";; qkv) echo "pin|GGML_CUDA_FUSE_GEMMA4_TAIL=0";; tail) echo "pin|GGML_CUDA_FUSE_GEMMA4_QKV=0";; esac; }
case "$1" in
build)
  ( cd "$W/m" && for f in "unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf" \
      "unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/mtp-gemma-4-26B-A4B-it.gguf" \
      "unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"; do
      curl -fL --retry 8 --retry-delay 10 -s -S -o "$(basename "$f")" "https://huggingface.co/$f" || echo "FAILED $f"; done > "$O/curl.log" 2>&1; echo "dl rc=$?" >> "$O/curl.log" ) &
  CP=$!
  { echo "runner ${RUNNER_NAME:-?}"; nproc; free -g; hipconfig --version; echo; } > "$O/diag.txt" 2>&1
  git -C "$S" init -q; git -C "$S" remote add up https://github.com/ggml-org/llama.cpp
  git -C "$S" fetch -q --depth 1 up ade310008647ae40fd48287d0eab6563c061fc31 || { log "FATAL fetch"; exit 1; }
  git -C "$S" checkout -q --detach FETCH_HEAD
  git -C "$S" apply --whitespace=nowarn "$Q/base.diff" || { log "FATAL base.diff"; exit 1; }
  log "base.diff applied sha256 $(sha256sum "$Q/base.diff" | cut -c1-16)"
  cmake -S "$S" -B "$S/bh" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=OFF \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_EXE_LINKER_FLAGS=-no-pie -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_HIP_COMPILER="$HIPCXX" -DCMAKE_PREFIX_PATH=/opt/rocm > "$O/configure.log" 2>&1 || { tail -40 "$O/configure.log"; log "FATAL configure"; exit 1; }
  T="llama-bench llama-completion llama-perplexity llama-server test-backend-ops"
  t=$SECONDS; cmake --build "$S/bh" --target $T -j "$(nproc)" > "$O/build_base.log" 2>&1 || { grep -E "error|FAILED" "$O/build_base.log" | head -30; log "FATAL base build"; exit 1; }
  mkdir -p "$B/base" && for x in $T; do cp "$S/bh/bin/$x" "$B/base/"; done; log "base built $((SECONDS-t)) s"
  git -C "$S" apply --whitespace=nowarn "$Q/pin.diff" || { log "FATAL pin.diff"; exit 1; }
  cmake -S "$S" -B "$S/bh" > /dev/null 2>&1  # pick up the new source file
  t=$SECONDS; cmake --build "$S/bh" --target $T -j "$(nproc)" > "$O/build_pin.log" 2>&1 || { grep -E "error|FAILED" "$O/build_pin.log" | head -30; log "FATAL pin build"; exit 1; }
  mkdir -p "$B/pin" && for x in $T; do cp "$S/bh/bin/$x" "$B/pin/"; done; log "pin built $((SECONDS-t)) s ($(grep -c ggml_cuda_try_fuse_gemma4 "$S/ggml/src/ggml-cuda/fusion.cu") markers)"
  wait $CP; cat "$O/curl.log"; ls -la "$W/m" | tee -a "$O/run.txt"
  ;;
correct)
  for a in pin kill base; do IFS='|' read X E <<< "$(armenv $a)"
    for op in GEMMA4_ATTN_TAIL ROPE_SET_ROWS RMS_NORM_MUL_ROPE; do
      env $E "$B/$X/test-backend-ops" test -b ROCm0 -o $op > "$O/tbo_${a}_$op.txt" 2>&1
      echo "$a $op rc=$? $(grep -E 'tests passed' "$O/tbo_${a}_$op.txt" | tail -1)" | tee -a "$O/tbo_summary.txt"; done; done
  for m in G QW; do M=${!m}
    GGML_CUDA_GEMMA4_FUSE_CENSUS=1 "$B/pin/llama-completion" -m "$M" -ngl 99 -fa on -c 4096 -p "The capital of France is" -n 8 --temp 0 -no-cnv -lv 4 > "$O/census_$m.txt" 2>&1
    echo "census $m: qkv=$(grep -c 'gemma4 fuse: qkv' "$O/census_$m.txt") tail=$(grep -c 'gemma4 fuse: tail' "$O/census_$m.txt")" | tee -a "$O/census_summary.txt"
    GGML_CUDA_GEMMA4_FUSE_CENSUS=1 env $KILL "$B/pin/llama-completion" -m "$M" -ngl 99 -fa on -c 4096 -p "The capital of France is" -n 8 --temp 0 -no-cnv -lv 4 > "$O/census_${m}_kill.txt" 2>&1
    echo "census $m kill: qkv=$(grep -c 'gemma4 fuse: qkv' "$O/census_${m}_kill.txt") tail=$(grep -c 'gemma4 fuse: tail' "$O/census_${m}_kill.txt")" | tee -a "$O/census_summary.txt"
  done
  P="Write a detailed story about a lighthouse keeper who discovers a strange signal from the sea. Include dialogue."
  for a in base pin kill; do IFS='|' read X E <<< "$(armenv $a)"
    for c in g_f16 g_q8 q_f16; do
      case $c in g_f16) M=$G; F="-fa on";; g_q8) M=$G; F="-fa on -ctk q8_0 -ctv q8_0";; q_f16) M=$QW; F="-fa on";; esac
      env $E "$B/$X/llama-completion" -m "$M" -ngl 99 $F -c 4096 -p "$P" -n 256 --temp 0 -s 1 -no-cnv --no-display-prompt > "$O/text_${a}_$c.txt" 2> "$O/text_${a}_$c.err"
      echo "$a $c $(md5sum < "$O/text_${a}_$c.txt" | cut -c1-12) bytes=$(wc -c < "$O/text_${a}_$c.txt")" | tee -a "$O/text_md5.txt"
    done; done
  for c in d_f16 d_q8; do
    case $c in d_f16) F="-fa on -ub 1";; d_q8) F="-fa on -ub 1 -ctk q8_0 -ctv q8_0";; esac
    for a in base pin; do IFS='|' read X E <<< "$(armenv $a)"
      env $E "$B/$X/llama-perplexity" -m "$G" -ngl 99 $F -f "$Q/wiki.test.raw" -c 128 -b 128 --chunks 50 --kl-divergence-base "$W/kl_${a}_$c.bin" > "$O/ppl_${a}_$c.txt" 2>&1
      echo "$a $c rc=$? $(grep -E 'Final estimate' "$O/ppl_${a}_$c.txt" | tail -1) sha=$(sha256sum < "$W/kl_${a}_$c.bin" | cut -c1-16)" | tee -a "$O/kl_summary.txt"
    done
    if cmp -s "$W/kl_base_$c.bin" "$W/kl_pin_$c.bin"; then echo "$c base vs pin logits: IDENTICAL" | tee -a "$O/kl_summary.txt"; else
      echo "$c base vs pin logits: DIFFERENT" | tee -a "$O/kl_summary.txt"
      "$B/pin/llama-perplexity" -m "$G" -ngl 99 $F -f "$Q/wiki.test.raw" -c 128 -b 128 --chunks 50 --kl-divergence-base "$W/kl_base_$c.bin" --kl-divergence > "$O/kld_pin_$c.txt" 2>&1
      grep -E "Mean    KLD|Maximum KLD|Same top p" "$O/kld_pin_$c.txt" | sed "s/^/$c /" | tee -a "$O/kl_summary.txt"; fi
  done
  ;;
bench)
  ORD=("base pin kill base2" "kill base2 pin base" "pin base base2 kill" "base2 kill base pin")
  for r in 0 1 2 3; do
    for a in ${ORD[$r]}; do IFS='|' read X E <<< "$(armenv $a)"
      env $E "$B/$X/llama-bench" -m "$G" -ngl 99 -fa 1 -p 512 -n 128 -d 0 -r 5 -o jsonl 2>> "$O/bench_err.log" | sed "s/^{/{\"arm\":\"$a\",\"round\":$r,/" >> "$O/bench.jsonl"
      env $E "$B/$X/llama-bench" -m "$G" -ngl 99 -fa 1 -p 0 -n 128 -d 8192 -r 3 -o jsonl 2>> "$O/bench_err.log" | sed "s/^{/{\"arm\":\"$a\",\"round\":$r,/" >> "$O/bench.jsonl"
      log "bench round $r $a done"
    done
  done
  ;;
server)
  P1="Write a detailed story about a lighthouse keeper who discovers a strange signal from the sea. Include dialogue."
  P2="Explain how a compiler turns source code into machine code, step by step, with examples in C."
  ORD=("base pin kill base2" "kill base2 base pin" "pin base base2 kill")
  for r in 0 1 2; do
    for a in ${ORD[$r]}; do IFS='|' read X E <<< "$(armenv $a)"
      env $E "$B/$X/llama-server" -m "$G" -md "$GM" --spec-type draft-mtp --spec-draft-n-max 2 -ngl 99 -ngld 99 -fa on -c 8192 -np 1 \
        --host 127.0.0.1 --port 18731 --no-webui > "$O/srv_${a}_$r.log" 2>&1 &
      SP=$!
      for k in $(seq 1 240); do curl -sf http://127.0.0.1:18731/health > /dev/null && break; sleep 1; done
      for pi in 1 2; do P=P$pi
        curl -s http://127.0.0.1:18731/completion -H 'Content-Type: application/json' \
          -d "$(python3 -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "n_predict": 512, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False}))' "${!P}")" \
          | python3 -c 'import json,sys,hashlib; d=json.load(sys.stdin); t=d.get("timings",{}); print(json.dumps({"arm":sys.argv[1],"round":int(sys.argv[2]),"prompt":int(sys.argv[3]),"tps":t.get("predicted_per_second"),"n":t.get("predicted_n"),"acc":[t.get("draft_n"),t.get("draft_n_accepted")],"md5":hashlib.md5(d.get("content","").encode()).hexdigest()[:12]}))' $a $r $pi >> "$O/server.jsonl"
      done
      kill $SP; wait $SP 2>/dev/null
      log "server round $r $a done"
    done
  done
  ;;
esac

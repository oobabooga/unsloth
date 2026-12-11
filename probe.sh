#!/usr/bin/env bash
# DC-091 diagnostic: why the MoE cache's device lookup never shows on gfx1151.
set -uo pipefail
W="$RUNNER_TEMP/w"; mkdir -p "$W"/{hf,tmp,logs}
export HF_HOME="$W/hf" TMPDIR="$W/tmp"
TAG=b13121-mix-284758d
curl -sSfL -o "$W/shim.c" "https://raw.githubusercontent.com/oobabooga/unsloth/${GITHUB_SHA}/shim.c"
gcc -O2 -shared -fPIC -o "$W/shim.so" "$W/shim.c" -ldl
curl -sSL -o "$W/l.tgz" "https://github.com/unslothai/llama.cpp/releases/download/$TAG/app-$TAG-linux-x64-rocm-gfx1151.tar.gz"
mkdir -p "$W/llama" && tar xzf "$W/l.tgz" -C "$W/llama"
SRV=$(find "$W/llama" -name llama-server -type f | head -1)
export LD_LIBRARY_PATH="$(dirname "$SRV"):${LD_LIBRARY_PATH:-}"
echo "== libs"; ls "$(dirname "$SRV")" | grep -iE "ggml|hip" ; nm -D "$(dirname "$SRV")"/libggml-hip.so 2>/dev/null | grep -iE "hipHostRegister|ggml_backend_host_map" ; ldd "$(dirname "$SRV")"/libggml-hip.so 2>/dev/null | grep -i hip
python3 -m venv "$W/venv"; . "$W/venv/bin/activate"; pip install -q -U huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir "$W/m" >/dev/null 2>&1
M=$(ls "$W"/m/UD-Q4_K_XL/*00001-of-00002.gguf)
SHORT=$(python3 -c 'print(" ".join(["The quick brown fox jumps over the lazy dog."]*60))')
for variant in plain shim; do
  log="$W/logs/$variant.log"
  pre=(); [ $variant = shim ] && pre=(env LD_PRELOAD="$W/shim.so")
  echo; echo "########## $variant"
  "${pre[@]}" "$SRV" -m "$M" --port 8181 --parallel 1 --flash-attn on --no-context-shift -c 262144 \
      --ubatch-size 2048 --cache-ram 8192 --jinja --fit off -ngl 99 -ot "exps=CPU" \
      --moe-cache-mib 6858 --no-warmup -lv 4 > "$log" 2>&1 &
  pid=$!
  for i in $(seq 1 1200); do kill -0 $pid 2>/dev/null || break; curl -sf localhost:8181/health >/dev/null 2>&1 && break; sleep 0.5; done
  curl -s -m 600 localhost:8181/completion -d "{\"prompt\": \"$SHORT\", \"n_predict\": 64, \"temperature\": 0}" >/dev/null
  grep -iE "moe|cache size|host_map|materializ|device_lookup|dc091|CPU_Mapped|ROCm0 model buffer|ROCm_Host|buffer type|overrid|exps|IGPU|integrated|uma" "$log" | grep -viE "kv_cache|llama_kv|ngram|prompt cache" | cut -c1-220 | sort | uniq -c | sort -rn | head -60
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 5
done
echo done

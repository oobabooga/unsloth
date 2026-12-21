#!/bin/bash
# Single-model variant of box244b.sh (same asset, sha, URLs, run244b.sh); one model per CI job so the two models run on two runners in parallel.
# usage: bash box1.sh WORKDIR gemma|qwen4
set -u
W=${1:?workdir}; SEL=${2:?gemma|qwen4}; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/bin" "$W/m"
TAG=b13171-mix-036ab38
A=app-$TAG-linux-x64-cpu.tar.gz
A_SHA=78bc6ae77c26fb9927de995894ba573a634e70b5261b6e6a1d3969bc2f086eee
[ -s "$W/$A" ] || curl -fsSL --retry 3 -o "$W/$A" "https://github.com/unslothai/llama.cpp/releases/download/$TAG/$A"
echo "$A_SHA  $W/$A" | sha256sum -c - || { echo "FAILED: asset sha"; exit 2; }
[ -x "$W/bin/llama-bench" ] || tar -xzf "$W/$A" -C "$W/bin"
ls -la "$W/bin" | head -40
hf_get() { [ -s "$W/m/$2" ] || curl -fsSL --retry 3 -o "$W/m/$2" "https://huggingface.co/$1/resolve/main/$2" || { echo "FAILED: $1/$2"; exit 2; }; }
RAM=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo); echo "RAM ${RAM} GiB"
if [ "$SEL" = gemma ]; then
  hf_get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
  MODELS=("$W/m/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
else
  [ "$RAM" -ge 56 ] || { echo "NOT_RUN: RAM ${RAM} GiB < 56 for Qwen4"; exit 3; }
  mkdir -p "$W/m/UD-Q4_K_XL"
  for i in 1 2; do hf_get unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf; done
  MODELS=("$W/m/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
fi
[ -s "$W/m/wiki.test.raw" ] || { curl -fsSL --retry 3 -o "$W/m/wikitext-2-raw-v1.zip" \
  https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
  python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('wikitext-2-raw/wiki.test.raw'))" \
  "$W/m/wikitext-2-raw-v1.zip" "$W/m/wiki.test.raw"; }
df -h "$W" | tail -1; uptime
TEXT="$W/m/wiki.test.raw" PP=${PP:-512,2048,4096} bash "$K/run244b.sh" "$W/bin" "$W/out" "${MODELS[@]}"

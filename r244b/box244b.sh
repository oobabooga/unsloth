#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Row 244(b) step 0 box driver (AMD CI gfx1151 Linux / DEGIMA 10015 Zen 5 / any non-AMX x86 Linux, CPU only, no GPU used).
# Fetches the r14.2 Linux x64 CPU asset (Studio's own CPU build; its loader picks zen4 on Zen 4/5, haswell on AVX2),
# gemma-4-26B-A4B and (if RAM >= 56 GiB) Qwen4-35B-A3B UD-Q4_K_XL plus wikitext-2 test, then runs run244b.sh.
# usage: bash box244b.sh WORKDIR        (needs curl, python3, ~60 GB disk; HF downloads are anonymous)
set -u
W=${1:?workdir}; K="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$W/bin" "$W/m"
TAG=b13171-mix-036ab38
A=app-$TAG-linux-x64-cpu.tar.gz
A_SHA=78bc6ae77c26fb9927de995894ba573a634e70b5261b6e6a1d3969bc2f086eee
[ -s "$W/$A" ] || curl -fsSL --retry 3 -o "$W/$A" "https://github.com/unslothai/llama.cpp/releases/download/$TAG/$A"
echo "$A_SHA  $W/$A" | sha256sum -c - || { echo "FAILED: asset sha"; exit 2; }
[ -x "$W/bin/llama-bench" ] || tar -xzf "$W/$A" -C "$W/bin"
hf_get() {  # repo file
  [ -s "$W/m/$2" ] || curl -fsSL --retry 3 -o "$W/m/$2" "https://huggingface.co/$1/resolve/main/$2" || { echo "FAILED: $1/$2"; exit 2; }
}
hf_get unsloth/gemma-4-26B-A4B-it-GGUF gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf
MODELS=("$W/m/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
RAM=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)
if [ "$RAM" -ge 56 ]; then
  mkdir -p "$W/m/UD-Q4_K_XL"
  for i in 1 2; do f=UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000$i-of-00002.gguf; hf_get unsloth/Qwen4-35B-A3B-GGUF "$f"; done
  MODELS+=("$W/m/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
else
  echo "RAM ${RAM} GiB < 56: Gemma only (Qwen4 needs ~40 GiB resident plus KV)"
fi
[ -s "$W/m/wiki.test.raw" ] || { curl -fsSL --retry 3 -o "$W/m/wikitext-2-raw-v1.zip" \
  https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip && \
  python3 -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('wikitext-2-raw/wiki.test.raw'))" \
  "$W/m/wikitext-2-raw-v1.zip" "$W/m/wiki.test.raw"; }
TEXT="$W/m/wiki.test.raw" PP=${PP:-512,2048,4096} bash "$K/run244b.sh" "$W/bin" "$W/out" "${MODELS[@]}"

#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# get.sh WORK: public models at pinned revisions and the published package, sha256 checked, no token
set -u; cd "$1" || exit 1; mkdir -p m/g26 m/q59 pk; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
get() { curl -fsSL -C - --retry 5 --retry-delay 10 -o "$4" "https://huggingface.co/unsloth/$1/resolve/$2/$3" && echo "$5  $4" | sha256sum -c -; }
G=gemma-4-26B-A4B-it-GGUF; GR=c099eb48e663fd284577b04978a94ffccb261841; Q=Qwen3.5-9B-GGUF; QR=3885219b6810b007914f3a7950a8d1b469d598a5
get $G $GR gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf m/g26/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c || exit 2
get $G $GR mmproj-BF16.gguf m/g26/mmproj-BF16.gguf 41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d || exit 2
get $G $GR mtp-gemma-4-26B-A4B-it.gguf m/g26/mtp-gemma-4-26B-A4B-it.gguf 6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b || exit 2
get $Q $QR Qwen3.5-9B-UD-Q4_K_XL.gguf m/q59/Qwen3.5-9B-UD-Q4_K_XL.gguf 6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293 || exit 2
get $Q $QR mmproj-BF16.gguf m/q59/mmproj-BF16.gguf 853698ce7aa6c7ba732478bad280240969ddf7b0fcbf93900046f63903a83383 || exit 2
T=b13729-mix-e7aa4c8; F=app-$T-linux-x64-rocm-gfx1151.tar.gz
curl -fsSL --retry 5 -o dl/$F https://github.com/unslothai/llama.cpp/releases/download/$T/$F && echo "e31c14eb09c24bf30778964e44540e4a8677a12e19f163e6c42ab7db3947430e  dl/$F" | sha256sum -c - && tar xzf dl/$F -C pk || exit 3
echo "GET ok"

#!/bin/bash
# box.sh WORK OUT: reference log probabilities of gemma-4-26B-A4B-it (unquantized BF16) with the published ROCm release. Public inputs, sha256 checked, no token.
set -u; W=${1:?}; O=${2:?}; K="$(cd "$(dirname "$0")" && pwd)"; mkdir -p "$W/b" "$O"; unset HF_TOKEN HUGGING_FACE_HUB_TOKEN GH_TOKEN GITHUB_TOKEN
A=app-b13656-mix-d67e382-linux-x64-rocm-gfx1151.tar.gz
curl -fsSL --retry 5 -o "$W/$A" "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-d67e382/$A" && echo "e0e5afb80b05df52970c2e080f95197d1968491a727e238d0932f8cbdedd947b  $W/$A" | sha256sum -c --quiet - || { echo "FAILED: release"; exit 2; }
tar xzf "$W/$A" -C "$W/b"; P=$(find "$W/b" -name llama-server | head -1); [ -n "$P" ] || { echo "FAILED: no llama-server"; exit 2; }
python3 -u "$K/ref.py" "$W" "$O" "$(dirname "$P")"

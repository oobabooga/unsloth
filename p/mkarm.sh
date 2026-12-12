#!/bin/bash
# mkarm.sh PREBUILT_DIR OVERLAY_DIR OUT_DIR : prebuilt (its ggml kept) with libllama/common/mtmd/server-impl/bench-impl + llama-server/bench replaced
set -e
PB=$1; OV=$2; OUT=$3
mkdir -p "$OUT"; cp -a "$PB"/. "$OUT"/
cd "$OUT"
rm -f ./libllama.so* ./libllama-common.so* ./libmtmd.so* ./libllama-server-impl.so ./libllama-bench-impl.so
cp -a "$OV"/. ./

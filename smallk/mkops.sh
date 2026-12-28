#!/bin/bash
# mkops.sh LIBDIR WORK PYTHON : the public operator test program of b13683-mix-c46bd51, compiled against the published libraries -> LIBDIR/test-backend-ops
set -e; D=$(readlink -f $1); W=$2; PY=$3; mkdir -p $W/src; curl -sSfL --retry 5 https://github.com/unslothai/llama.cpp/releases/download/b13683-mix-c46bd51/llama.cpp-source-b13683-mix-c46bd51.tar.gz | tar xz --strip-components=1 -C $W/src; cd $W/src
if command -v g++ > /dev/null; then CXX=g++; else $PY -m pip -q install ziglang; CXX="$PY -m ziglang c++"; fi; echo "compiler $CXX"
for f in tests/test-backend-ops/*.cpp; do echo $f; done | xargs -P 8 -I{} sh -c "$CXX -std=c++17 -O1 -w -DGGML_BACKEND_DL -Iggml/include -Iggml/src -Itests -Itests/test-backend-ops -c {} -o {}.o"
L=$(ls $D/libggml.so* | head -1); B=$(ls $D/libggml-base.so* | head -1); $CXX -o $D/test-backend-ops tests/test-backend-ops/*.o $L $B -lpthread -ldl -Wl,--allow-shlib-undefined; ls -la $D/test-backend-ops

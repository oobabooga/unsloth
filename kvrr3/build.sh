#!/bin/bash
# libllama / common / mtmd / llama-server of r14.2 and r14.2 + f4.patch; ggml is unchanged by the patch, so the release bundle's ggml libraries are reused.
set -eo pipefail
K=$(cd "$(dirname "$0")" && pwd); cd "$AMD_CI_WORK"; mkdir -p out/ov b; cd b
curl -fsSL --retry 5 -o s.tgz https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz
echo "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2  s.tgz" | sha256sum -c
command -v ninja >/dev/null || python3 -m pip install -q --user --break-system-packages ninja || python3 -m pip install -q --user ninja; command -v cmake >/dev/null || python3 -m pip install -q --user --break-system-packages cmake; export PATH="$HOME/.local/bin:$PATH"
gcc --version | sed -n 1p; cmake --version | sed -n 1p; ldd --version | sed -n 1p; nproc
for n in r142 f4; do
  mkdir -p $n; tar -xzf s.tgz -C $n --strip-components=1; if [ $n = f4 ]; then (cd f4 && patch -p1 -s < "$K/f4.patch"); fi
  G=""; if command -v ninja >/dev/null; then G="-G Ninja"; fi
  cmake -S $n -B b_$n $G -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DLLAMA_BUILD_NUMBER=13171 -DLLAMA_BUILD_COMMIT=$n 2>&1 | tail -5
  t=$(date +%s); cmake --build b_$n --target llama-server -j "$(nproc)" 2>&1 | tail -4; echo "built $n in $(( $(date +%s) - t )) s"
  o=../out/ov/$n; mkdir -p $o; cp -a b_$n/bin/llama-server b_$n/bin/libllama-server-impl.so b_$n/bin/libllama.so* b_$n/bin/libllama-common.so* b_$n/bin/libmtmd.so* $o/; strip --strip-unneeded $o/*.so* $o/llama-server; ls -la $o
done
cd ../out && tar -cJf ov.tar.xz ov && sha256sum $(find ov -type f) ov.tar.xz | tee ov.sha256 && find ov -type f -delete; echo BUILD_OK

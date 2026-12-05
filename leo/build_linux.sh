#!/bin/bash
# build_linux.sh "VARIANTS": ggml-org/llama.cpp b12966 (9a811bab) + leo/base_vs_b12966.patch = base (pin set 08ecbc87abd), then each
# head = base + leo/<v>_vs_base.patch, built incrementally in the same tree and build dir (same flags for every tree).
# HIP gfx1151 with the runner's /opt/rocm (the F7 / q4amd recipe), Release, static, tests on; targets below.
# Every applied tree is checked against leo/TREES (git write-tree). Bins -> $AMD_CI_WORK/bins/<name>/; status -> $OUT/build_status.txt.
set +e
VARIANTS=${1:-"p345 pall p321"}
W="$AMD_CI_WORK"; OUT="$W/out"; L="$GITHUB_WORKSPACE/leo"; S="$W/src"; B="$W/build"
TARGETS="llama-server llama-completion llama-perplexity test-backend-ops"
UP=9a811bab3c4242226acfcdff4b75e64d590a1e0f
mkdir -p "$OUT" "$W/bins"
ST="$OUT/build_status.txt"
say() { echo "$*" | tee -a "$ST"; }
export HIPCXX=/opt/rocm/llvm/bin/clang HIP_PATH=/opt/rocm ROCM_PATH=/opt/rocm PATH="/opt/rocm/bin:$PATH"
{ echo "runner ${RUNNER_NAME:-?}"; uname -a; nproc; free -m; /opt/rocm/bin/hipconfig --version; echo; cmake --version | head -1; ninja --version
  for f in /sys/class/drm/card*/device/mem_info_vram_total /sys/class/drm/card*/device/mem_info_gtt_total; do echo "$f $(cat "$f")"; done
  /opt/rocm/bin/rocminfo 2>/dev/null | grep -m3 -E "Marketing Name|gfx1"; df -h "$W" | tail -1; } > "$OUT/host_diag.txt" 2>&1
cat "$OUT/host_diag.txt"
git init -q "$S"; git -C "$S" config core.autocrlf false; git -C "$S" config user.email ci@example.invalid; git -C "$S" config user.name ci
git -C "$S" remote add origin https://github.com/ggml-org/llama.cpp
git -C "$S" fetch -q --depth 1 origin "$UP" && git -C "$S" checkout -q --detach FETCH_HEAD || { say "FATAL fetch $UP"; exit 1; }
[ "$(git -C "$S" rev-parse HEAD)" = "$UP" ] || { say "FATAL upstream sha"; exit 1; }
check() { # name
  local t; t=$(git -C "$S" write-tree); local want; want=$(grep "^$1 " "$L/TREES" | cut -d' ' -f2)
  say "tree $1 $t want $want $([ "$t" = "$want" ] && echo MATCH || echo MISMATCH)"
  [ "$t" = "$want" ]
}
build() { # name
  local t0; t0=$(date +%s)
  cmake --build "$B" --target $TARGETS -j "$(nproc)" > "$OUT/build_$1.log" 2>&1
  local rc=$?
  say "build $1 rc=$rc $(( $(date +%s) - t0 )) s"
  if [ $rc -ne 0 ]; then grep -E " error:|error:|FAILED" "$OUT/build_$1.log" | head -40 | tee -a "$ST"; return 1; fi
  mkdir -p "$W/bins/$1"; for x in $TARGETS; do cp "$B/bin/$x" "$W/bins/$1/" || { say "FATAL missing $x ($1)"; return 1; }; done
  md5sum "$W/bins/$1"/* | sed "s|$W/bins/||" | tee -a "$ST"
  return 0
}
git -C "$S" apply --index --whitespace=nowarn "$L/base_vs_b12966.patch" || { say "FATAL base patch"; exit 1; }
check base || exit 1
git -C "$S" commit -q -m base
t0=$(date +%s)
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP_ROCWMMA_FATTN=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_EXE_LINKER_FLAGS=-no-pie \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_HIP_COMPILER="$HIPCXX" -DCMAKE_PREFIX_PATH=/opt/rocm \
  > "$OUT/configure.log" 2>&1 || { tail -40 "$OUT/configure.log"; say "FATAL configure"; exit 1; }
grep -E "^GGML_HIP|^GGML_NATIVE|^AMDGPU_TARGETS|^GPU_TARGETS|^CMAKE_BUILD_TYPE" "$B/CMakeCache.txt" | tee -a "$ST"
say "configure $(( $(date +%s) - t0 )) s"
build base || say "FATAL base build"
for v in $VARIANTS; do
  git -C "$S" reset -q --hard HEAD
  pv=$v; [ "${v%h}" != "$v" ] && pv=${v%h}
  git -C "$S" apply --index --whitespace=nowarn "$L/${pv}_vs_base.patch" || { say "FATAL $v patch"; continue; }
  # <v>h = the PR + leo/hipfix.patch (test-only: hip.h maps cudaDriverGetVersion, which #345's HIP path calls and hip.h lacks)
  [ "$pv" != "$v" ] && { git -C "$S" apply --index --whitespace=nowarn "$L/hipfix.patch" || { say "FATAL $v hipfix"; continue; }; }
  check "$v" || continue
  build "$v" || say "FATAL $v build"
done
git -C "$S" reset -q --hard HEAD
ls "$W/bins"

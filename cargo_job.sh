# cargo_job.sh "BUILD TREES" "TEST TREES": programs, then the suites; trees are src/NAME.tgz
set -u; W=$AMD_CI_WORK/cargo; O=$AMD_CI_WORK/out; mkdir -p $W $O; H=$PWD; log() { echo "[$(date +%T)] $*"; }
export HOME=$W/home CARGO_HOME=$W/cargo RUSTUP_HOME=$W/rustup CARGO_INCREMENTAL=0 CARGO_TERM_PROGRESS_WHEN=never CARGO_BUILD_JOBS=16; mkdir -p $HOME $W/bin
curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none 2>&1 | tail -1
python3 -m venv $W/v 2>/dev/null || { python3 -m pip install -q --user --break-system-packages uv; python3 -m uv venv --seed $W/v; }; $W/v/bin/python -m pip install -q ziglang cargo-zigbuild 2>&1 | tail -2; export PATH=$W/bin:$W/v/bin:$CARGO_HOME/bin:$PATH
printf '#!/bin/sh\nexec %s -m ziglang "$@"\n' $W/v/bin/python > $W/bin/zig; chmod +x $W/bin/zig; which gcc cc rg git; nproc; uptime
command -v cc > /dev/null || { printf '#!/bin/sh\nexec zig cc "$@"\n' > $W/bin/cc; chmod +x $W/bin/cc; }
curl -sSfL $(curl -sSf https://api.github.com/repos/bytecodealliance/wasm-tools/releases/latest | grep -o 'https[^"]*x86_64-linux.tar.gz' | head -1) | tar xz -C $W/bin --strip-components 1
for t in $1 $2; do mkdir -p $W/$t; tar xzf $H/src/$t.tgz -C $W/$t; done
F=$(echo $1 $2 | cut -d' ' -f1); cd $W/$F/mimir; cargo --version; rustup target add x86_64-unknown-linux-gnu wasm32-wasip2; rustup component add clippy rustfmt
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
for t in $2; do (cd $W/$t/mimir; cargo guests 2>&1 | tail -1; cargo test --locked -p mimir-cli --bin mimir -p mimir-memory --test incremental_control -p mimir-agent --lib --no-run 2>&1 | tail -4; log built $t); done
run() { n=0; f=0; for i in $(seq 30); do n=$((n+1)); (cd $W/$1/mimir && cargo test --locked $2 -- $3 2>&1) | grep -q "test result: ok" || f=$((f+1)); done; echo "REPEAT $1 $3 failed $f of $n"; }
for r in 1 2; do for t in $2; do run $t "-p mimir-cli --bin mimir" saved_branch_configuration; run $t "-p mimir-cli --bin mimir" shutdown_outcome_tests; run $t "-p mimir-memory --test incremental_control" ""; run $t "-p mimir-agent --lib" runner_preserves_shell; done; done 2>&1 | tee $O/repeat.txt
log ALLDONE

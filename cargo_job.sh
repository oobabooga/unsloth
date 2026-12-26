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
for t in $1; do cd $W/$t/mimir; CARGO_TARGET_DIR=$W/tb_$t cargo zigbuild --locked --release --target x86_64-unknown-linux-gnu.2.31 -p mimir-cli --bin mimir 2>&1 | grep -vE 'Compiling|Download' | tail -5; cp $W/tb_$t/x86_64-unknown-linux-gnu/release/mimir $O/mimir_$t; sha256sum $O/mimir_$t; log built $t; done
if [ -d $H/a1 ]; then cd $H/a1; gunzip -k *.gz; chmod +x base b7 2>/dev/null; cp $O/mimir_$F new; chmod +x new; export TMPDIR=$W/tmp; mkdir -p $TMPDIR $O/ln $O/lnm; nproc
  for r in 1 2 3; do for a in base b7 new; do python3 long.py run ./$a $a$r big 524288 known $O/lnm/$a.$r.json | cut -c1-250; done; done
  python3 a1plan.py > plan.txt; while read s w m; do for a in base new; do echo $a $s $w $m; done; done < plan.txt | xargs -P 4 -L 1 bash -c 'timeout 1500 python3 long.py run ./$0 $0 $1 $2 $3 '$O'/ln/$0.$1.$2.$3.json > /dev/null'; python3 cmpl.py $O/ln base new > $O/a1.txt; log scripted; fi
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
for t in $2; do cd $W/$t/mimir; cargo guests 2>&1 | tail -2
  T=$(ls crates/*/tests/*.rs | xargs -n1 basename | sed 's/.rs$//' | grep -v external_frontend | sed 's/^/--test /' | tr '\n' ' ')
  { cargo test --locked --workspace --no-fail-fast --lib --bins; cargo test --locked --workspace --no-fail-fast $T; } > $O/test_$t.txt 2>&1; log tested $t
  grep -E '^test result' $O/test_$t.txt | awk '{p+=$4; f+=$6} END {print "passed", p, "failed", f}'; grep -E '^test .*FAILED|^error' $O/test_$t.txt | sort -u
  { cargo fmt --all --check; cargo clippy --locked --workspace --all-targets --message-format short 2>&1 | grep -E 'warning|error' | sed -E 's/:[0-9]+:[0-9]+:/:/' | sort | uniq -c; } > $O/lint_$t.txt 2>&1; log lint $t; done
log ALLDONE

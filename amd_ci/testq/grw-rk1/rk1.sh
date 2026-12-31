# one machine, four questions on gfx1151: cost of the rounded bf16 products, their tests, and what three old workarounds cost now that the unsafe instructions are repaired
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); echo "CORE $CORE"; cd $M
mkdir -p $M/pyt; tar xzf $here/pytest.tgz -C $M/pyt; tar xzf $here/slog.tgz -C $M/pyt; P=$M/pyt:$here; HEAD=0; case $CORE in *states/head*) HEAD=1;; esac
if [ $HEAD = 1 ]; then BASE=${CORE%/head*}/base${CORE##*states/head}; export CORE_TESTS=$CORE/tests; ls -d $BASE/unsloth
i=0; for a in base head head base; do i=$((i+1)); t=$CORE; [ $a = base ] && t=$BASE; PYTHONPATH=$t:$P:${PYTHONPATH:-} TRITON_CACHE_DIR=$M/tri_$a timeout 200 python -u $here/kern.py $a$i > $out/k$i.log 2>&1; grep -hE '^(KERN|TREE)' $out/k$i.log; grep -qE '^KERN.*one token \(1' $out/k$i.log || tail -4 $out/k$i.log; done; fi
( cd $CORE/tests; PYTHONPATH=$P:${PYTHONPATH:-} TRITON_CACHE_DIR=$M/t TORCHINDUCTOR_CACHE_DIR=$M/tind timeout 400 python -m pytest -q -o addopts= -p no:cacheprovider test_decode_fused_rope.py test_qk_norm_rope.py test_rope_bf16_fma.py test_glu_fp16_backward_overflow.py test_glu_non_contiguous.py > $out/tests.log 2>&1 < /dev/null; echo "== tests rc $? $(tail -1 $out/tests.log | cut -c1-200)"; grep -E '^FAILED|^ERROR' $out/tests.log | cut -c1-230 | head -40 )
if [ $HEAD = 1 ]; then export UNSLOTH_TRITON_FAST_LAUNCH=0 TORCHINDUCTOR_CACHE_DIR=$M/ind TRITON_CACHE_DIR=$M/tri UNSLOTH_COMPILE_LOCATION=$M/comp
timeout 400 python -u $here/speed.py > $out/speed.log 2>&1; grep -hE '^SPEED|illegal' $out/speed.log || tail -3 $out/speed.log
for c in plain compiled compiled plain; do for b in 16 4; do timeout 150 python -u $here/gemma3t.py $c 256 $b gc > $out/g_$c$b.log 2>&1; grep -hE '^STEPMS|illegal|Error' $out/g_$c$b.log | tail -2; done; done
for s in "8 4 512" "8 4 2048"; do for t in "16 4" "32 4" "64 4" "64 8" "0 0"; do set -- $s; timeout 120 python -u $here/flex.py $t $1 $2 $3 256 > $out/f.log 2>&1; rc=$?; grep -hE '^FLEXMS|illegal' $out/f.log || { echo "FLEXMS tile $t heads $s rc $rc"; tail -3 $out/f.log; }; done; done
timeout 300 python -u $here/dw8.py > $out/dw8.log 2>&1; grep -hE '^DW8|illegal' $out/dw8.log || tail -5 $out/dw8.log; fi
echo RK1DONE; exit 0

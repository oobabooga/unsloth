# SwiGLU, GEGLU, RoPE and QK norm kernels of gfx1151 before and after: time (A B B A A B, one process each) and error, then their tests
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); echo "CORE $CORE"; cd $M
mkdir -p $M/pyt; tar xzf $here/pytest.tgz -C $M/pyt; tar xzf $here/slog.tgz -C $M/pyt; P=$M/pyt:$here
case $CORE in *states/head*) BASE=${CORE%/head*}/base${CORE##*states/head}; export CORE_TESTS=$CORE/tests; ls -d $BASE/unsloth
i=0; for a in base head head base base head; do i=$((i+1)); t=$CORE; [ $a = base ] && t=$BASE; PYTHONPATH=$t:$P:${PYTHONPATH:-} TRITON_CACHE_DIR=$M/tri_$a timeout 200 python -u $here/kern.py $a$i > $out/k$i.log 2>&1; grep -hE '^(KERN|TREE)' $out/k$i.log; grep -qE '^KERN.*one token \(1' $out/k$i.log || tail -4 $out/k$i.log; done;; esac
cd $CORE/tests; PYTHONPATH=$P:${PYTHONPATH:-} TRITON_CACHE_DIR=$M/t TORCHINDUCTOR_CACHE_DIR=$M/ind timeout 500 python -m pytest -q -o addopts= -p no:cacheprovider test_decode_fused_rope.py test_qk_norm_rope.py test_rope_bf16_fma.py test_glu_fp16_backward_overflow.py test_glu_non_contiguous.py > $out/tests.log 2>&1 < /dev/null; echo "== tests rc $? $(tail -1 $out/tests.log | cut -c1-200)"; grep -E '^FAILED|^ERROR' $out/tests.log | cut -c1-230 | head -40
echo RR7DONE; exit 0

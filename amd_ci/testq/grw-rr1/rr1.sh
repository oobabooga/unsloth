# rope kernels on gfx1151 in bf16: error against float64, the ten red cells of test_decode_fused_rope.py, time
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$M/tri TORCHINDUCTOR_CACHE_DIR=$M/ind
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); export CORE_TESTS=$CORE/tests; echo "CORE $CORE"
mkdir -p $M/pyt; tar xzf $here/pytest.tgz -C $M/pyt; export PYTHONPATH=$M/pyt:$here:$CORE_TESTS:${PYTHONPATH:-}
for i in 1 2; do python -u $here/err.py 2>&1 | grep -vE 'Warning|warn' | tail -12 | cut -c1-300; done
cd $CORE_TESTS; timeout 600 python -m pytest -q -o addopts= -p no:cacheprovider test_decode_fused_rope.py test_qk_norm_rope.py test_rms_rope_compile.py test_rope_bf16_fma.py test_rope_kernel_layouts.py test_rope_constexpr_recompiles.py test_rope_symbolic_layout_strides.py test_rope_long_indexing_meta.py test_rope_sequence_tables.py > $out/tests.log 2>&1 < /dev/null; echo "== tests rc $? $(tail -1 $out/tests.log | cut -c1-200)"; grep -E '^FAILED|^ERROR' $out/tests.log | cut -c1-260 | head -40
echo RR1DONE; exit 0

# GGUF tests with a compiled decode, on the card
Z=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth_zoo').origin)))"); out=${TESTQ_OUT:-.}; echo "ZOO $Z"; cd $Z/tests || { echo NOTESTS; exit 5; }
T=$(ls test_gguf_table_graph_cache_key.py test_gguf_compiled_fused_rows.py test_gguf_dequant_fast_launch.py test_gguf_kernels.py test_gguf_grouped_decode_gemv.py test_gguf_kernels_launch_contract.py 2>/dev/null)
PYTHONPATH=$Z:${PYTHONPATH:-} timeout 900 python -m pytest -q -o addopts= -p no:cacheprovider $T > $out/tests.log 2>&1 < /dev/null; echo "== rc $? $(tail -1 $out/tests.log | cut -c1-200)"; grep -E "^(FAILED|ERROR)" $out/tests.log | cut -c1-230 | head -30; exit 0

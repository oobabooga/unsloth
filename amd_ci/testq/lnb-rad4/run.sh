set -u; python -m pip install -q 'bitsandbytes>=0.50.2' pytest || uv pip install -q 'bitsandbytes>=0.50.2' pytest
for a in ours pkg pkg ours; do python -u prof.py $a 2>&1 | tee -a $TESTQ_OUT/$a.txt | grep -E 'prompts|^##|Error'; done
H=$PWD; C=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); mkdir -p t/tests; cp -r $C/unsloth t/; cp test_*.py t/tests/; cd t/tests
PYTHONPATH=$H/t:${PYTHONPATH:-} python -m pytest -o addopts= -q test_nf4_rows_hip.py test_mlp_inference_down_proj_out.py 2>&1 | tee $TESTQ_OUT/pytest.txt | tail -30

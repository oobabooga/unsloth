# Radeon gfx1151: did kernels with an unsafe dual instruction return wrong numbers without a crash? Every launch repaired and unrepaired on the same inputs, bits compared: training runs, then the tests of core and zoo. Then: which machine code a second process loads from old caches
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth').origin)" 2>/dev/null)" in *states/head*) ;; *) echo ONLY THE BRANCH HAS THE SWITCH; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out/dual; M=$(mktemp -d); export HF_HUB_OFFLINE=1 UNSLOTH_TRITON_FAST_LAUNCH=0 DUAL_OUT=$out/dual; F=UNSLOTH_TRITON_DUAL_ISSUE_FIX
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))" 2>/dev/null); ls -d $CORE/tests
VOCAB=1 LAYERS=2 python $here/make.py $M/moe q3 b16 > $out/make1.log 2>&1; VOCAB=1 LAYERS=2 python $here/make.py $M/moe4 q3 > $out/make2.log 2>&1; python $here/make.py $M/small q3 b16 small > $out/make3.log 2>&1; python $here/dense.py $M/dense $M/small > $out/make4.log 2>&1; python $here/gd.py make $M/q35 > $out/make5.log 2>&1; grep -h MADE $out/make*.log
C(){ echo "TORCHINDUCTOR_CACHE_DIR=$M/c_$1/ind TRITON_CACHE_DIR=$M/c_$1/tri UNSLOTH_COMPILE_LOCATION=$M/c_$1/comp"; }
sum(){ python - "$out/dual" "$1" <<'P'
import glob, json, os, sys
T = {}
for f in glob.glob(sys.argv[1] + "/dual_*.txt"):
    for l in open(f):
        d = json.loads(l[5:]); t = T.setdefault(d["name"], dict(launches = 0, pairs = 0, checked = 0, unstable = 0, runs = 0, wrong_runs = 0, wrong_inputs = 0, worst = 0.0, note = "")); 
        for k in t: t[k] = max(t[k], d[k] or 0) if k in ("pairs", "worst") else d[k] if k == "note" else t[k] + d[k]
    os.rename(f, f.replace("dual_", "done_"))
print("GROUP", sys.argv[2], "kernels", len(T), "with unsafe pairs", sum(t["pairs"] > 0 for t in T.values()), "of them wrong", sum(t["wrong_runs"] > 0 for t in T.values()))
for n, t in sorted(T.items(), key = lambda x: -x[1]["wrong_runs"]):
    if t["pairs"]: print("KERNEL", n, {k: v for k, v in t.items() if k != "note" or t["wrong_runs"]})
P
}
w(){ t=$1; shift; ( cd $M; env $(C plug) "$@" > $out/$t.log 2>&1 < /dev/null ); echo "== $t rc $? at $SECONDS s"; grep -hE "FAULT|illegal memory" $out/$t.log | head -2 | cut -c1-200; sum $t; }
P="python -u $here/withplug.py dualplug"
w dense STEPS=4 LEN=1024 timeout 300 $P $here/step.py $M/dense a; w dense_eager UNSLOTH_BLOCK_COMPILE=0 STEPS=4 LEN=1024 timeout 300 $P $here/step.py $M/dense a
w moe STEPS=4 LEN=1024 timeout 300 $P $here/step.py $M/moe a; w moe4 FOUR=1 STEPS=4 LEN=1024 timeout 300 $P $here/step.py $M/moe4 a
w q35 timeout 300 $P $here/gd.py step $M/q35 a; w q35_eager UNSLOTH_BLOCK_COMPILE=0 timeout 300 $P $here/gd.py step $M/q35 a
mkdir -p $M/zoo/tests $M/pyt; tar xzf $here/pytest.tgz -C $M/pyt; export PYTHONPATH=$M/pyt:${PYTHONPATH:-}; python -m pytest --version; tar xzf $here/zootests.tgz -C $M/zoo/tests
t(){ n=$1; d=$2; shift 2; ( cd $d; env $(C plug) PYTHONPATH=$here:${PYTHONPATH:-} timeout ${LIM:-300} python -m pytest -q -x --maxfail=1000 -o addopts= -p dualplug -p no:cacheprovider "$@" > $out/$n.log 2>&1 < /dev/null ); echo "== $n rc $? at $SECONDS s $(tail -1 $out/$n.log | cut -c1-150)"; grep -hE "FAULT|illegal memory" $out/$n.log | head -2 | cut -c1-200; sum $n; }
cd $M/zoo/tests; Z1=$(ls test_moe_*.py); Z2=$(ls test_mxfp4*.py test_gguf_*.py test_packed*.py test_nf4_*.py test_routed*.py test_gpt_oss_*.py); Z3=$(ls test_fused_linear*.py test_gdn_*.py test_fla_*.py test_merged*.py test_spec*.py test_sparse*.py test_det*.py test_rocm*.py); cd - > /dev/null
LIM=420 t zoo_other $M/zoo/tests $Z3; LIM=420 t zoo_quant $M/zoo/tests $Z2; LIM=420 t zoo_moe $M/zoo/tests $Z1
LIM=420 t core $CORE/tests $(cd $CORE/tests; ls test_bf16_stochastic_rounding_fused_gpu.py test_bf16_stochastic_rounding_multi_tensor_gpu.py test_decode_fused_rope.py test_fp8_lora.py test_glu_non_contiguous.py test_int8_lora_rocm_gpu.py test_muon_8bit.py test_muon_gram_ns.py test_nemochonk_fused_steps.py test_nf4_triton_gemv.py test_nvfp4_gemv.py test_rmsnorm_weight_grad.py test_rope_kernel_layouts.py test_nf4_non_contiguous_out.py test_int4_packed_cache_and_strides.py test_triton_kernel_binaries.py)
for r in "old 0" "new 1" "second_process 1"; do set -- $r; for m in dense moe; do ( cd $M; env $(C both) $F=$2 TAG=$1_$m UNSLOTH_TRITON_FAST_LAUNCH=1 STEPS=4 LEN=1024 timeout 300 python -u $here/withplug.py loadcheck $here/step.py $M/$m x > $out/load_$1_$m.log 2>&1 < /dev/null ); grep -h "^LOADED" $out/load_$1_$m.log || tail -3 $out/load_$1_$m.log | cut -c1-200; done; done
echo RD6DONE; exit 0

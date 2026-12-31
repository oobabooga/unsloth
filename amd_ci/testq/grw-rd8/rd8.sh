# Radeon gfx1151: did kernels with an unsafe dual instruction return wrong numbers without a crash? Every launch repaired and unrepaired on the same inputs, bits compared: training runs, then the tests of core and zoo. Then: which machine code a second process loads from old caches
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth').origin)" 2>/dev/null)" in *states/head*) ;; *) echo ONLY THE BRANCH HAS THE SWITCH; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out/dual; M=$(mktemp -d); export PYTHONPATH=$here:${PYTHONPATH:-} HF_HUB_OFFLINE=1 UNSLOTH_TRITON_FAST_LAUNCH=0 DUAL_OUT=$out/dual; F=UNSLOTH_TRITON_DUAL_ISSUE_FIX
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))" 2>/dev/null); ls -d $CORE/tests
python $here/make.py $M/small q3 b16 small > $out/make1.log 2>&1; python $here/make.py $M/small4 q3 small > $out/make2.log 2>&1; grep -h MADE $out/make*.log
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
P="python -u $here/withplug.py dualplug"; export DUAL_PER_SHAPE=100000 DUAL_PER_NAME=100000
# the module whose kernel dies: each launch repaired twice and unrepaired twice on the same inputs. An unrepaired launch can end the process: what was compared until then is kept
for i in 1 2 3 4 5 6 7 8 9 10; do w exp_$i DUAL_RUNS=2 REP=60 SEED=$i timeout 150 $P $here/crash.py $M/small x; grep -hE "^(OKAY|DIED|FAULT)" $out/exp_$i.log | cut -c1-140; done
for i in 1 2 3; do w exp4_$i DUAL_RUNS=2 REP=60 SEED=$i timeout 150 $P $here/crash.py $M/small4 x; grep -hE "^(OKAY|DIED|FAULT)" $out/exp4_$i.log | cut -c1-140; done
export DUAL_PER_SHAPE=3 DUAL_PER_NAME=40
VOCAB=1 LAYERS=2 python $here/make.py $M/moe q3 b16 > $out/make3.log 2>&1; VOCAB=1 LAYERS=2 python $here/make.py $M/moe4 q3 > $out/make4.log 2>&1; python $here/dense.py $M/dense $M/small > $out/make5.log 2>&1; python $here/gd.py make $M/q35 > $out/make6.log 2>&1
E="UNSLOTH_BLOCK_COMPILE=0"
w dense $E STEPS=4 LEN=1024 timeout 200 $P $here/step.py $M/dense a; w moe $E STEPS=4 LEN=1024 timeout 200 $P $here/step.py $M/moe a; w moe4 $E FOUR=1 STEPS=4 LEN=1024 timeout 200 $P $here/step.py $M/moe4 a; w q35 $E timeout 200 $P $here/gd.py step $M/q35 a
mkdir -p $M/pyt $M/zoo/tests; tar xzf $here/pytest.tgz -C $M/pyt; tar xzf $here/zootests.tgz -C $M/zoo/tests; export PYTHONPATH=$M/pyt:${PYTHONPATH:-}
( cd $CORE/tests; env $(C plug) timeout 300 python -m pytest -q -o addopts= -p dualplug -p no:cacheprovider test_decode_fused_rope.py test_fp8_lora.py test_glu_non_contiguous.py test_int8_lora_rocm_gpu.py test_muon_8bit.py test_nf4_triton_gemv.py test_nvfp4_gemv.py test_rmsnorm_weight_grad.py test_rope_kernel_layouts.py test_bf16_stochastic_rounding_fused_gpu.py > $out/core.log 2>&1 < /dev/null ); echo "== core $(tail -1 $out/core.log | cut -c1-150)"; sum core
( cd $M/zoo/tests; env $(C plug) timeout 420 python -m pytest -q -o addopts= -p dualplug -p no:cacheprovider $(ls test_moe_grouped*.py test_moe_triton*.py) > $out/zoo.log 2>&1 < /dev/null ); echo "== zoo $(tail -1 $out/zoo.log | cut -c1-150)"; sum zoo
echo RD8DONE; exit 0

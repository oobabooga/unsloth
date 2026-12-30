# Radeon: which change of the dying kernel's own machine code keeps it alive? A or B as buffer loads (main, unchanged; no timing)
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth_zoo').origin)" 2>/dev/null)" in *states/head*) echo SECOND ARM IS THE SAME CODE; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
one(){ t=$1; shift; ( cd $M; env "$@" timeout 60 python -u $here/k.py $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; l=$(grep -hE "^(OKAY|DIED|DIFF)" $out/$t.log | head -2 | cut -c1-90 | sed 's/AcceleratorError.*//' | tr '\n' ' '); echo -n "${l:-NO LINE $t rc $rc $(tail -1 $out/$t.log | cut -c1-120)} | "; }
for o in a b; do one first_$o OUT=$o LAUNCHES=1 TRITON_CACHE_DIR=$M/$o; done; echo
for m in none vgpr96 vgpr128 every salu valu mem vmem undual nodelay wmma cu nopref; do for o in a b; do cp -r $M/$o $M/${m}_$o; python $here/mod.py $M/${m}_$o $m 2>&1 | grep -E "MOD|Error" | cut -c1-90 | tr '\n' ' '; for i in 1 2 3; do one ${m}_${o}$i OUT=$o SEED=$i LAUNCHES=6000 TRITON_CACHE_DIR=$M/${m}_$o; done; echo; done; done
for i in 1 2 3; do one flat$i OUT=abcn SEED=$i LAUNCHES=6000 AMDGCN_USE_BUFFER_OPS=0; one stages1_$i OUT=abcn SEED=$i LAUNCHES=6000 STAGES=1; one bk8_$i OUT=abcn SEED=$i LAUNCHES=6000 BK=8; one bk32_$i OUT=abcn SEED=$i LAUNCHES=6000 BK=32 EVEN=0; one bk32s1_$i OUT=abcn SEED=$i LAUNCHES=6000 BK=32 EVEN=0 STAGES=1; echo; done
echo XC5DONE; exit 0

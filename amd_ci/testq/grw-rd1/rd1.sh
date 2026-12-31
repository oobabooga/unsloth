# Radeon gfx1151: the repair of dual instructions: crash of the experts module, the crashing kernel and its cost at small and real sizes, HIP C++ rows kernels
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth').origin)" 2>/dev/null)" in *states/head*) ;; *) echo ONLY THE BRANCH HAS THE SWITCH; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
F=UNSLOTH_TRITON_DUAL_ISSUE_FIX
python $here/make.py $M/small q3 b16 small > $out/make.log 2>&1
c(){ t=crash_$1_$2; ( cd $M; env $F=$1 TRITON_CACHE_DIR=$M/tri$1 SEED=$2 REP=60 timeout 150 python -u $here/crash.py $M/small $t > $out/$t.log 2>&1 < /dev/null ); echo "$t $(grep -hE '^(OKAY|DIED|FAULT)' $out/$t.log | cut -c1-150 | tr '\n' ' ') | at $SECONDS s"; }
for i in 1 2 3 4 5; do c 0 $i; c 1 $i; done
one(){ t=$1; shift; ( cd $M; env "$@" timeout 90 python -u $here/k.py $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; r=$(grep -hE "^(TIME|DIED|OKAY)" $out/$t.log | cut -c1-110); echo "${r:-NO LINE $t rc $rc}"; }
for i in 1 2 3; do one long_fixed_$i OUT=abcn SEED=$i LAUNCHES=20000 $F=1; done
export WARM=1 OUT=abcn
for i in 1 2 3; do for s in "loraA E=8 ROWS=131072 K=16 N=64 BM=32 BN=64 BK=16 LAUNCHES=1500" "q3down E=128 ROWS=16384 K=768 N=2048 BM=32 BN=64 BK=32 LAUNCHES=60" "q3up E=128 ROWS=16384 K=2048 N=1536 BM=32 BN=64 BK=32 LAUNCHES=40" "mix E=8 ROWS=4096 K=4096 N=14336 BM=64 BN=64 BK=32 WARPS=8 LAUNCHES=10"; do set -- $s; n=$1; shift
one ${n}_now_$i "$@" $F=0; one ${n}_fixed_$i "$@" $F=1; one ${n}_nobuf_$i "$@" $F=0 AMDGCN_USE_BUFFER_OPS=0; one ${n}_stage1_$i "$@" $F=0 STAGES=1; done; done
for i in 1 2 3; do for f in 0 1; do echo "rows switch $f round $i"; ( cd $M; env $F=$f UNSLOTH_HIP_CACHE_DIR=$M/hip timeout 200 python -u $here/rows.py $M/rows$f.pt > $out/rows_${f}_$i.log 2>&1 < /dev/null ); grep -hE "^ROWS|Error" $out/rows_${f}_$i.log; done; done
python -c "
import torch; a, b = (torch.load('$M/rows%d.pt' % i) for i in (0, 1)); print('ROWS SAME VALUES', {k: bool(torch.equal(a[k], b[k])) for k in a})"
echo RD1DONE; exit 0

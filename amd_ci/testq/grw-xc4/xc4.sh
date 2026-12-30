# Radeon: at which address does the kernel fault, which operand is it, and which side? (main, unchanged; no timing)
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth_zoo').origin)" 2>/dev/null)" in *states/head*) echo SECOND ARM IS THE SAME CODE; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=$out/tri
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
one(){ t=$1; shift; ( cd $M; env "$@" timeout 60 python -u $here/k.py $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; l=$(grep -hE "^(OKAY|DIED|DIFF|FAULTAT)" $out/$t.log | head -3 | cut -c1-420 | sed 's/AcceleratorError.*//'); echo "${l:-NO LINE $t rc $rc $(tail -1 $out/$t.log | cut -c1-200)}"; }
one all1 SEED=1; one all2 SEED=2; one all3 SEED=3
for o in a b c n _; do one only_${o}1 OUT=$o SEED=1; one only_${o}2 OUT=$o SEED=2; done
one touched1 TOUCH=1 NAP=2 SEED=1; one touched2 TOUCH=1 NAP=2 SEED=2
for o in a b c; do one ${o}_before1 OUT=$o PRE=8 SEED=1; one ${o}_before2 OUT=$o PRE=8 SEED=2; one ${o}_behind1 OUT=$o POST=8 SEED=1; one ${o}_behind2 OUT=$o POST=8 SEED=2; done
for v in "STAGES=1" "K=32 BK=32" "N=128 BN=128" "BK=8" "BK=32 EVEN=0"; do for i in 1 2; do t=v_$(echo $v | tr ' =' '__')_$i; one $t SEED=$i $v; done; done
(dmesg 2>&1 || true) | grep -iE "fault|amdgpu" | tail -12 | cut -c1-250 | sed 's/^/DMESG /'
ls -R $out/tri | wc -l; echo XC4DONE; exit 0

# Radeon: the dying kernel writes down its own row numbers when they are out of range, at two places (main, unchanged source; no timing)
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth_zoo').origin)" 2>/dev/null)" in *states/head*) echo SECOND ARM IS THE SAME CODE; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
one(){ t=$1; shift; ( cd $M; env "$@" timeout 60 python -u $here/k.py $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; grep -hE "^(OKAY|DIED|DIFF|ROWS|  TILE|FAULTAT)" $out/$t.log | head -${HEADS:-8} | cut -c1-330 | sed 's/AcceleratorError.*//' || echo "NO LINE $t rc $rc $(tail -1 $out/$t.log | cut -c1-120)"; }
one first_a OUT=a LAUNCHES=1 TRITON_CACHE_DIR=$M/a
for m in dbg dbg0; do cp -r $M/a $M/$m; python $here/mod.py $M/$m $m 2>&1 | grep -E "MOD|Error" | cut -c1-120; for i in 1 2 3 4; do HEADS=$([ $i = 1 ] && echo 12 || echo 5) one ${m}$i OUT=a SEED=$i DBG=1 LAUNCHES=6000 TRITON_CACHE_DIR=$M/$m; done; done
echo XC6DONE; exit 0

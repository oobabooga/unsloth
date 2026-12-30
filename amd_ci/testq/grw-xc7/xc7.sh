# Radeon: the row numbers of every lane of the dying kernel, just after they are computed and just before the store (main, unchanged source; no timing)
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth_zoo').origin)" 2>/dev/null)" in *states/head*) echo SECOND ARM IS THE SAME CODE; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
one(){ t=$1; shift; ( cd $M; env "$@" timeout 60 python -u $here/k.py $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; grep -hE "^(OKAY|DIED|PLACE|  WRONG|  SCAL|FAULTAT|Trace|[A-Za-z]*Error)" $out/$t.log | head -${HEADS:-14} | cut -c1-420 | sed 's/AcceleratorError.*//'; }
HEADS=1 one first_a OUT=a LAUNCHES=1 TRITON_CACHE_DIR=$M/a
for m in full; do cp -r $M/a $M/$m; python $here/mod.py $M/$m $m 2>&1 | grep -E "MOD|Error" | cut -c1-120; for i in 1 2 3; do HEADS=26 one ${m}$i OUT=a SEED=$i DBG=1 LAUNCHES=60 TRITON_CACHE_DIR=$M/$m; done; done
echo XC7DONE; exit 0

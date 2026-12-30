# Radeon: the machine-code changes of grw-xc5 again, this time really loaded (a copied Triton cache still names the first folder's files, so grw-xc5 to xc7 ran the unchanged kernel); main, no timing
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth_zoo').origin)" 2>/dev/null)" in *states/head*) echo SECOND ARM IS THE SAME CODE; exit 0;; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; exit 0; }
one(){ t=$1; shift; ( cd $M; env "$@" timeout 60 python -u $here/k.py $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; r=$(grep -hE "^(OKAY|DIED)" $out/$t.log | cut -c1-60 | sed 's/AcceleratorError.*//'); echo "${r:-NO LINE $t rc $rc}"; }
one first_a OUT=a LAUNCHES=1 TRITON_CACHE_DIR=$M/a; one first_b OUT=b LAUNCHES=1 TRITON_CACHE_DIR=$M/b
for o in a b; do for m in none every valu salu vmem mem undual nodelay wmma nopref vgpr72 vgpr96 cu; do cp -r $M/$o $M/${m}_$o; done; done; cp -r $M/a $M/full
for m in full; do python $here/mod.py $M/$m $m 2>&1 | grep -E "MOVED|MOD|Error" | cut -c1-120; done
mv $M/a $M/a_gone; mv $M/b $M/b_gone    # nothing can load the first folders' files any more
for i in 1 2 3; do one full$i OUT=a SEED=$i DBG=1 LAUNCHES=60 TRITON_CACHE_DIR=$M/full; grep -hE "^(PLACE|  WRONG|  SCAL|FAULTAT)" $out/full$i.log | head -24 | cut -c1-420; done
for m in none every valu salu vmem mem undual nodelay wmma nopref vgpr72 vgpr96 cu; do for o in a b; do python $here/mod.py $M/${m}_$o $m 2>&1 | grep -E "MOVED|MOD|Error" | tr '\n' ' ' | cut -c1-120; for i in 1 2 3; do one ${m}_$o$i OUT=$o SEED=$i LAUNCHES=1500 TRITON_CACHE_DIR=$M/${m}_$o; done | tr '\n' '|'; echo; done; done
echo XC8DONE; exit 0

# Radeon gfx1151: training as now, with dual instructions repaired, and without buffer loads, in turn, caches of their own
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth').origin)" 2>/dev/null)" in *states/head*) ;; *) [ -n "${DRY:-}" ] || { echo ONLY THE BRANCH HAS THE SWITCH; exit 0; };; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1; G=1
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; [ -n "${DRY:-}" ] || exit 0; G=0; }
[ $G = 1 ] && { SM=; S=14; L=1024; } || { SM=small; S=6; L=32; }
VOCAB=1 LAYERS=2 python $here/make.py $M/moe q3 b16 $SM > $out/make1.log 2>&1; VOCAB=1 LAYERS=2 python $here/make.py $M/moe4 q3 $SM > $out/make2.log 2>&1; python $here/make.py $M/small q3 b16 small > $out/make3.log 2>&1; python $here/dense.py $M/dense $M/small > $out/make4.log 2>&1; grep -h MADE $out/make*.log
set_(){ F=UNSLOTH_TRITON_DUAL_ISSUE_FIX; case $1 in now) B="$F=0";; fixed) B="$F=1";; nobuf) B="$F=0 AMDGCN_USE_BUFFER_OPS=0";; esac; C="TORCHINDUCTOR_CACHE_DIR=$M/c_$1/ind TRITON_CACHE_DIR=$M/c_$1/tri UNSLOTH_COMPILE_LOCATION=$M/c_$1/comp UNSLOTH_HIP_CACHE_DIR=$M/c_$1/hip"; }
s(){ set_ $1; t=step_$2_$1_$3; w=$(mktemp -d); ( cd $w; env $B $C FOUR=$4 LEN=$L STEPS=$S timeout 300 python -u $here/step.py $M/$2 $t > $out/$t.log 2>&1 < /dev/null ); rc=$?; echo "$(grep -h '^FIRST' $out/$t.log | cut -c1-520) rc $rc | at $SECONDS s"; [ $rc = 0 ] || grep -hE "Error" $out/$t.log | tail -2 | cut -c1-200; }
for m in "dense 0" "moe 0" "moe4 1"; do for r in "now 0" "fixed 0" "nobuf 0" "now 1" "fixed 1" "nobuf 1" "fixed 2" "now 2" "now 3" "fixed 3"; do set -- $m $r; s $3 $1 $4 $2; done; done
F=UNSLOTH_TRITON_DUAL_ISSUE_FIX; [ $G = 1 ] && for i in 1 2 3 4 5; do for f in 0 1; do t=crash_${f}_$i; ( cd $M; env $F=$f TRITON_CACHE_DIR=$M/tri$f SEED=$i REP=60 timeout 150 python -u $here/crash.py $M/small $t > $out/$t.log 2>&1 < /dev/null ); echo "$t rc $? $(grep -hE '^(OKAY|DIED|FAULT)' $out/$t.log | cut -c1-150 | tr '\n' ' ') | at $SECONDS s"; done; done
echo RD5DONE; exit 0

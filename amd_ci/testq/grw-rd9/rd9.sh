# Radeon gfx1151, today's main: the repair of dual instructions on / off, each cold start with caches of its own, then a second process with the caches of the first: first step, step, start to end
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth').origin)" 2>/dev/null)" in *states/head*) ;; *) [ -n "${DRY:-}" ] || { echo ONLY THE BRANCH HAS THE SWITCH; exit 0; };; esac
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1; G=1; F=UNSLOTH_TRITON_DUAL_ISSUE_FIX
python -c "import torch, sys, triton; print('VERSIONS', torch.__version__, triton.__version__); sys.exit(not torch.cuda.is_available())" || { echo NO CARD; [ -n "${DRY:-}" ] || exit 0; G=0; }
[ $G = 1 ] && { SM=; S=16; L=1024; R="1 0 0 1 1 0"; } || { SM=small; S=5; L=32; R="1 0"; }
python $here/make.py $M/small q3 b16 small > $out/make3.log 2>&1; python $here/dense.py $M/dense $M/small > $out/make4.log 2>&1; VOCAB=1 LAYERS=2 python $here/make.py $M/moe q3 b16 $SM > $out/make1.log 2>&1; VOCAB=1 LAYERS=2 python $here/make.py $M/moe4 q3 $SM > $out/make2.log 2>&1; grep -h MADE $out/make*.log
one(){ t=$1_$2_$3_$4; c=$M/c_$1_$3; w=$(mktemp -d); a=$SECONDS; ( cd $w; env $F=$2 TORCHINDUCTOR_CACHE_DIR=$c/ind TRITON_CACHE_DIR=$c/tri UNSLOTH_COMPILE_LOCATION=$c/comp UNSLOTH_HIP_CACHE_DIR=$c/hip FOUR=$5 LEN=$L STEPS=$S timeout 300 python -u $here/step.py $M/$1 $t > $out/$t.log 2>&1 < /dev/null ); rc=$?
grep -h '^FIRST' $out/$t.log | python -c "
import json, sys
for l in sys.stdin: d = json.loads(l[6:]); print('STEP', d['tag'], 'first', d['first'], 'second', d['second'], 'median', d['median'], 'low', d['low'], 'MiB', d['peak_mib'], 'loss', d['loss'][:3], d['loss'][-1])"; echo "   rc $rc whole $((SECONDS - a)) s | at $SECONDS s"; [ $rc = 0 ] || grep -hE "Error|not protected" $out/$t.log | tail -2 | cut -c1-200; grep -h "not protected" $out/$t.log | head -1; }
for m in "dense 0" "moe 0" "moe4 1"; do set -- $m; i=0; for f in $R; do i=$((i+1)); one $1 $f $i cold $2; one $1 $f $i warm $2; [ $i -le 2 ] && env $F=1 python $here/pairs.py $M/c_$1_$i "$1 repair $f" 2>/dev/null | grep PAIRS; done; done
echo RD9DONE; exit 0

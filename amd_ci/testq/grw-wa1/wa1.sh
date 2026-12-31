# old Radeon workarounds with the repair of the unsafe dual instructions off and on: does each fault come back without the repair, and stay away with it?
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
export CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); case $CORE in *states/head*) ;; *) echo "base arm: nothing to do"; echo WA1DONE; exit 0;; esac
mkdir -p $M/pyt $M/z; tar xzf $here/pytest.tgz -C $M/pyt; tar xzf $here/zt.tgz -C $M/z; cd $M
r(){ n=$1; l=$2; shift 2; mkdir -p $M/c/$F-$n; env UNSLOTH_TRITON_DUAL_ISSUE_FIX=$F UNSLOTH_TRITON_FAST_LAUNCH=0 TORCHINDUCTOR_CACHE_DIR=$M/c/$F-$n/ind TRITON_CACHE_DIR=$M/c/$F-$n/tri UNSLOTH_COMPILE_LOCATION=$M/c/$F-$n/comp timeout $l python -u "$@" > $out/$n.$F.log 2>&1 < /dev/null; echo "== repair $F $n rc $? at $SECONDS s"; }
for F in 0 1; do
  r flex 420 $here/flex.py; grep -hE '^(FLEX|INSTALL)|Error|illegal' $out/flex.$F.log | cut -c1-200
  r dw 300 $here/dw.py; grep -hE '^DW|Error|illegal' $out/dw.$F.log | cut -c1-200
  for h in 64 256; do for b in 16 4; do for c in plain compiled; do r gemma3_${h}_${b}_$c 150 $here/gemma3.py $c $h $b gc; grep -hE '^GEMMA3|Error|illegal' $out/gemma3_${h}_${b}_$c.$F.log | tail -2 | cut -c1-600; done; done; done
  PYTHONPATH=$M/pyt:$here:$CORE/tests:$CORE/tests/_shared r nf4rows 200 -m pytest -q -o addopts= -p wa_off -p no:cacheprovider --rootdir $CORE/tests $CORE/tests/test_nf4_triton_gemv.py -k 'rows and not rocm'; tail -1 $out/nf4rows.$F.log | cut -c1-200; grep -E '^FAILED' $out/nf4rows.$F.log | cut -c1-200 | head -12
  ( cd $M/z/tests; PYTHONPATH=$M/pyt:$here:$M/z/tests r ggufrows 300 -m pytest -q -o addopts= -p wa_off -p no:cacheprovider test_gguf_kernels.py -k 'gemv_rows' ); tail -1 $out/ggufrows.$F.log | cut -c1-200; grep -E '^FAILED|^ERROR' $out/ggufrows.$F.log | cut -c1-200 | head -12
done
echo WA1DONE; exit 0

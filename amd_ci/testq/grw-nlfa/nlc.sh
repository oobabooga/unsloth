# per new row length: what compiles. Arms share the card one after the other; every arm starts with its own empty caches unless WARM
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p "$out"; BAD=0
NLC_DRY=1 python $here/nlc.py dry x x 1 || exit 2
python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { echo "no card"; exit 0; }
d=$(mktemp -d); trap 'rm -rf "${d:?}"' EXIT; mkdir -p $d/m; python $here/gguf_fam.py $here/qw_xs.xz $d/m/m.gguf || exit 5
c(){ t=$1; shift; echo "== $t at $SECONDS"; ( cd $d && timeout ${LIM:-13m} python -u $here/nlc.py $t "$@" ) > $out/$t.log 2>&1 < /dev/null; tr '\r' '\n' < $out/$t.log | grep -aE "^(TREE|STEP|WHERE|SUM)" | cut -c1-1500; tr '\r' '\n' < $out/$t.log | grep -aE "Recompiling function|triggered by|^ *- [0-9]+/[0-9]+" | sort | uniq -c | sort -rn | head -${REC:-14} | cut -c1-260; grep -aq "^DONE" $out/$t.log || { echo "$t NOT DONE"; tr '\r' '\n' < $out/$t.log | tail -5 | cut -c1-400; BAD=1; }; }
export TORCH_LOGS=recompiles
base(){ [ -d $d/old ] || { mkdir -p $d/old; p=$(python -c "import importlib.util as u, os; print(os.path.dirname(u.find_spec('unsloth').origin))" | tail -1); cp -r $p $d/old/unsloth; cp $here/old_block_compile.py $d/old/unsloth/models/_block_compile.py; }; O=${PYTHONPATH:-}; export PYTHONPATH=$d/old:$O; c "$@"; export PYTHONPATH=$O; }   # main without the repair
po(){ [ -d $d/po ] || { mkdir -p $d/po; p=$(python -c "import importlib.util as u, os; print(os.path.dirname(u.find_spec('unsloth').origin))" | tail -1); cp -r $p $d/po/unsloth; cp $here/pass_block_compile.py $d/po/unsloth/models/_block_compile.py; }; O=${PYTHONPATH:-}; export PYTHONPATH=$d/po:$O; c "$@"; export PYTHONPATH=$O; }   # the graph pass alone
rel(){ [ -d $d/rel ] || { mkdir -p $d/rel; ls $here/*.whl > /dev/null 2>&1 || { mkdir $d/whl; python -m pip download -q --no-deps -d $d/whl unsloth==2026.12.19 unsloth_zoo==2026.12.16 || uvx pip download -q --no-deps -d $d/whl unsloth==2026.12.19 unsloth_zoo==2026.12.16; }; for w in $here/*.whl $d/whl/*.whl; do [ -f $w ] && python -m zipfile -e $w $d/rel; done; }; O=${PYTHONPATH:-}; export PYTHONPATH=$d/rel:$O; c "$@"; export PYTHONPATH=$O; }   # the same arm with the released pair from PyPI
. $here/${ARMS:-arms2.sh}
echo "NLCDONE BAD=$BAD"; exit 0

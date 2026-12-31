# all Triton kernels that our tests build on gfx1151: which multiply in bf16 (cut off by Triton before 3.9), and what the repair leaves
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out/dot $out/logs; M=$(mktemp -d); export HF_HUB_OFFLINE=1 DOT_OUT=$out/dot UNSLOTH_TRITON_FAST_LAUNCH=0
export CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); case $CORE in *states/head*) ;; *) echo "base arm: nothing to do"; echo RR4DONE; exit 0;; esac
mkdir -p $M/pyt $M/z; tar xzf $here/pytest.tgz -C $M/pyt; tar xzf $here/slog.tgz -C $M/pyt; tar xzf $here/zoo.tgz -C $M/z
one(){ g=$1; i=$2; d=$3; x=$4; shift 4; c=$M/c/$g$i; mkdir -p $c; ( cd $d; env TORCHINDUCTOR_CACHE_DIR=$c/ind TRITON_CACHE_DIR=$c/tri UNSLOTH_COMPILE_LOCATION=$c/comp $x timeout -k 10 330 python -m pytest -q -o addopts= -p dotplug -p no:cacheprovider --continue-on-collection-errors $([ $g = studio ] && echo --noconftest) "$@" > $out/logs/$g$i.log 2>&1 < /dev/null ); echo "$g$i $(tail -1 $out/logs/$g$i.log | cut -c1-110)"; }
export -f one; export out M here
group(){ g=$1; d=$2; x=$3; n=$4; export PYTHONPATH=$M/pyt:$here:$5; shift 5; i=0; printf '%s\n' "$@" | xargs -n $n | while read -r l; do i=$((i+1)); echo "$g $i $d $x $l"; done > $M/$g.txt; xargs -P 4 -L 1 bash -c 'one "$@"' _ < $M/$g.txt; echo "== group $g at $SECONDS s"; }
G=$(basename "$0" .sh); [ $G = rr4c ] && { cd $CORE/tests; K="unsloth\.kernels|triton_kernels|_triton"
C=$(grep -lE "$K" test_*.py | grep -vE 'gloo|nccl|mlx|_cpu|cuda_graph|staging|ci_plan|version|windows|install')
group core $CORE/tests A=1 8 $CORE/tests $C; }
[ $G = rr4z ] && { cd $M/z/tests; Z=$(ls test_*.py | grep -vE 'gloo|nccl|mlx|_cpu|windows'); group zoo $M/z/tests A=1 8 $M/z/tests $Z; }
[ $G = rr4s ] && { cd $CORE/studio/backend/tests; S=$(grep -lE "triton" test_*.py | grep -vE 'windows|mlx|install'); group studio $CORE/studio/backend/tests UNSLOTH_IS_PRESENT=1 8 $CORE/studio/backend $S; }
cat $out/dot/*.txt | sort | python -c "
import sys, collections
T = collections.OrderedDict()
for l in sys.stdin:
    n, a, b = l.rsplit(' ', 2); t = T.setdefault(n, [0, 0, 0, 0]); t[0] += 1; t[1] += int(a) > 0; t[2] = max(t[2], int(a)); t[3] = max(t[3], int(b))
print('SCAN kernels', len(T), 'hit', sum(t[1] > 0 for t in T.values()), 'left after the repair', sum(t[3] > 0 for t in T.values()))
for n, t in T.items():
    if t[1]: print('HIT', n, 'builds', t[0], 'with cut off products', t[1], 'most', t[2], 'left', t[3])
print('CLEAN', ' '.join(n for n, t in T.items() if not t[1]))
" | tee $out/scan.txt
echo RR4DONE; exit 0

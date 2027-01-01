# run.sh "CELL CELL ..." [SECONDS] : each cell is MODEL.FORMAT.TRAINER, on 2026.12.19 + 2026.12.16 (old) and on the trees of the job (new), in turns old / new, new / old. Results: lines CELL in $out/*.log, table.py reads them
set -u; # the cut headers lie beside the scripts (rented card) or in heads/
here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; export HF_HUB_OFFLINE=1 UNSLOTH_DISABLE_STATISTICS=1; M=$(mktemp -d -p "${WORK:-$PWD}")
clean(){ python - "$@" <<'P'
import shutil, sys
for x in sys.argv[1:]: shutil.rmtree(x, ignore_errors = True)
P
}
trap 'clean "$M"' EXIT
root(){ python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('$1').origin)))"; }; C=$(root unsloth); Z=$(root unsloth_zoo); case $C in *states/base*) echo 'BASE: nothing to run, both arms run in the head state'; exit 0;; esac; python -m pip --version > /dev/null 2>&1 && I='python -m pip install -q' || I='uv pip install -q --python '$(which python)
if [ -n "${SITE:-}" ]; then HF_HUB_OFFLINE=0 $I --target $M/site transformers==5.27.1 huggingface_hub tokenizers safetensors > $out/pip.log 2>&1; $I --target $M/site --no-deps trl==1.20.0 peft==0.20.0 accelerate==1.16.0 compressed-tensors==0.20.1 >> $out/pip.log 2>&1; export PYTHONPATH=$M/site:${PYTHONPATH:-}; fi
if [ -f $here/old19.tgz ]; then mkdir $M/old; tar xzf $here/old19.tgz -C $M/old; elif [ -d "${OLD:-$here/old}/unsloth" ]; then ln -s "${OLD:-$here/old}" $M/old; else mkdir $M/old; $I --no-deps --target $M/old unsloth==2026.12.19 unsloth_zoo==2026.12.16 >> $out/pip.log 2>&1; fi; [ -d $M/old/unsloth ] || { echo "OLD RELEASE MISSING"; tail -3 $out/pip.log; exit 1; }
P0=${PYTHONPATH:-}; F=; [ -d $M/site ] && F=$M/site:; declare -A T=([old]=$F$M/old:$P0 [new]=$F$C:$Z:$P0)   # the package set first: the zoo of the Radeon runners lies in a folder with its own Transformers
for a in old new; do PYTHONPATH=${T[$a]} python -c "import unsloth, unsloth_zoo, transformers, trl, peft, torch; print('ARM $a', unsloth.__version__, unsloth_zoo.__version__, unsloth.__file__, transformers.__version__, trl.__version__, peft.__version__, torch.__version__)" > $out/arm.$a.log 2>&1; grep "^ARM" $out/arm.$a.log || { echo "ARM $a DOES NOT IMPORT"; tail -4 $out/arm.$a.log; exit 1; }; [ -z "$F" ] || grep -q ' 5.27.1 ' $out/arm.$a.log || { echo "WRONG TRANSFORMERS"; exit 1; }; done
[ -n "${DRY:-}" ] || python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" || { python -m py_compile $here/*.py && echo "NO CARD: arms and scripts rehearsed"; exit 0; }
mk(){ d=$M/m/$1; [ -d $d ] && return 0; mkdir -p $M/m; case $1 in
 *.gguf_*) python $here/mk.py $H/${1%%.*}.xz:${1#*.gguf_} $d;;
 ds.mx|ds.st|nc.st|db.mx) k=nc; unset OWN_BIG; [ $1 = db.mx ] && { export OWN_BIG=1; k=mx; }; [ $1 = ds.st ] && k=ds; [ $1 = ds.mx ] && k=mx; mkdir -p $M/own/tests; [ -e $M/own/unsloth ] || ln -s $C/unsloth $M/own/unsloth; cp $here/own_make.py $here/_nemochonk_reference.py $here/pytest_stub.py $here/test_parallel_deepseek_v41_gloo.py $M/own/tests/; ( cd $M; PYTHONPATH=${T[new]} python own/tests/own_make.py $k $d );;
 *) python $here/mk.py $H/$1.st.xz $d;; esac > $out/make.$1.log 2>&1; grep -q "^MADE" $out/make.$1.log && { grep -h "^MADE" $out/make.$1.log | cut -c1-200; return 0; }; { echo "NOT MADE $1"; tail -4 $out/make.$1.log | cut -c1-300; return 1; }; }
H=$here; [ -d $here/heads ] && H=$here/heads
END=$((SECONDS + ${2:-100000})); n=0
for f in $here/half_*.tgz; do [ -f "$f" ] || continue; h=$(basename $f .tgz); h=${h#half_}; mkdir -p $M/h/$h; tar xzf $f -C $M/h/$h; done   # half_c_X.tgz = a core, half_z_X.tgz = a zoo; arm X_Y = core X with zoo Y
mkdir -p $M/h/c_old $M/h/z_old; ln -s $M/old/unsloth $M/h/c_old/unsloth; ln -s $M/old/unsloth_zoo $M/h/z_old/unsloth_zoo; ln -s $M/old/unsloth_zoo_downloads $M/h/z_old/unsloth_zoo_downloads
half(){ case $1 in c_new) echo $C;; z_new) echo $Z;; *) echo $M/h/$1;; esac; }
one(){ # ARM CELL TAG
 case $1 in *_*) T[$1]=$F$(half c_${1%%_*}):$(half z_${1##*_}):$P0;; esac
 a=$1; c=$2; w=$(mktemp -d -p $M); mkdir -p $M/c.$a $M/t.$a; ( cd $w; ulimit -c 0; PYTHONPATH=${T[$a]} TMPDIR=$M/t.$a TORCHINDUCTOR_CACHE_DIR=$M/c.$a/ind TRITON_CACHE_DIR=$M/c.$a/tri UNSLOTH_COMPILE_LOCATION=$M/c.$a/comp timeout ${LIM:-420} python -u $here/cell.py $kind $M/m/$src $fmt $c.$a > $out/$3.log 2>&1 < /dev/null ); rc=$?; [ -z "${KEEPCOMP:-}" ] || { mkdir -p $out/comp.$a; cp $M/c.$a/comp/*.py $out/comp.$a/; }; clean "$w"
 l=$(grep -a "^CELL" $out/$3.log); [ -n "$l" ] || { l="CELL {\"tag\": \"$c.$a\", \"ok\": false, \"phase\": \"killed\", \"error\": \"exit code $rc\", \"at\": \"\"}"; echo "$l" >> $out/$3.log; }; echo "$l" | cut -c1-1500; echo "  at $SECONDS s"; }
last=; for c in $1; do IFS=. read -r m f kind <<< "$c"; case $f in
 gguf_*) src=$m.$f; fmt=gguf;; mx) src=$m.mx; fmt=mxfp4;; nvfp4|fp8c) src=$m.$f; fmt=$f;; nf4) src=$m.nf4; fmt=nf4;; mxf) src=$m.mxf; fmt=mxfp4;; fp8r) src=$m.fp8; fmt=fp8;;
 int8|bnb8|4bit|bf16|fp8) fmt=$f; src=$m.bf16; case $m in ds|nc) src=$m.st;; esac;; *) echo "UNKNOWN $c"; continue;; esac
 [ $SECONDS -lt $END ] || { echo "NOT RUN (time) $c"; continue; }
 if [ "$src" != "$last" ]; then [ -n "$last" ] && clean "$M/m/$last" "$M/t.old" "$M/t.new"; last=$src; fi; mk $src || { for a in ${ONLY:-old new}; do echo "CELL {\"tag\": \"$c.$a\", \"ok\": false, \"phase\": \"model not made\", \"error\": \"see make.$src.log\", \"at\": \"\"}" | tee -a $out/$c.$a.1.log; done; continue; }
 n=$((n + 1)); O=${ONLY:-old new}; [ -z "${ONLY:-}" ] && [ $((n % 2)) = 0 ] && O="new old"; i=0; for a in $O; do i=$((i + 1)); one $a $c $c.$a.$i; done; done
if [ -f $here/monday_exports.py ] && [ $SECONDS -lt $END ]; then for a in old new; do w=$(mktemp -d -p $M); mkdir -p $M/c.$a $M/t.$a   # ADP's export table, once per arm
 ( cd $w; UNSLOTH_IS_PRESENT=1 PYTHONPATH=${T[$a]} TMPDIR=$M/t.$a TORCHINDUCTOR_CACHE_DIR=$M/c.$a/ind TRITON_CACHE_DIR=$M/c.$a/tri UNSLOTH_COMPILE_LOCATION=$M/c.$a/comp timeout ${EXPLIM:-720} python -u $here/monday_exports.py --tag $a --out $out > $out/exports.$a.log 2>&1 < /dev/null ); rc=$?; clean "$w"; grep -a "^EXPORT" $out/exports.$a.log | cut -c1-400; echo "EXPORTS $a exit $rc at $SECONDS s"; done; fi
python $here/table.py $out; echo "FSTDONE cells $n"

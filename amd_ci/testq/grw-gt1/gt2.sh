here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; S=$(cd $here/../src && pwd); F=$(mktemp -d); cp -r $S/core $S/zoo $F/
(cd $F/core && patch -p1 -s < $here/core.patch) && (cd $F/zoo && patch -p1 -s < $here/zoo.patch) || { echo PATCH FAILED; exit 4; }
export UNSLOTH_IS_PRESENT=1 HF_HUB_OFFLINE=1; nvidia-smi -L; which g++
go(){ tag=$1; kind=$2; R=$3; Z=$4; own=$5; shift 5; t=$(mktemp -d); tar xzf $here/tests_$kind.tgz -C $t; ln -s $own $t/$(basename $own); cd $t; PYTHONPATH=$t:$t/tests:$t/tests/_shared:$R:$Z timeout 10m python -m pytest -q -p no:cacheprovider -o addopts= --tb=short -rfE "$@" > $out/$tag.log 2>&1 < /dev/null; echo "== $tag rc $? $(tail -1 $out/$tag.log)"; grep -E "^(FAILED|ERROR|E  )" $out/$tag.log | cut -c1-250 | head -12; cd $here; }
go core_fix core $F/core $F/zoo $F/core/unsloth tests/test_nf4_experts_cuda.py
one=tests/test_block_swap.py::test_auto_depth_counts_one_step_per_backward_under_non_reentrant_checkpointing_without_an_owner
go base_one zoo $S/core $S/zoo $S/zoo/unsloth_zoo $one
go fix_one zoo $F/core $F/zoo $F/zoo/unsloth_zoo $one
go base_file zoo $S/core $S/zoo $S/zoo/unsloth_zoo tests/test_block_swap.py
go fix_file zoo $F/core $F/zoo $F/zoo/unsloth_zoo tests/test_block_swap.py tests/test_offloaded_experts_share_the_card.py
echo GTDONE

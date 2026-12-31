# Radeon gfx1151: single kernels, generation, and training without torch.compile, with cut off and rounded bf16 products
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
case "$(python -c "import importlib.util as u; print(u.find_spec('unsloth').origin)")" in *states/head*) ;; *) echo "base arm: nothing to do"; echo RR6DONE; exit 0;; esac
cd $M; E(){ echo "TORCHINDUCTOR_CACHE_DIR=$M/$1/ind TRITON_CACHE_DIR=$M/$1/tri UNSLOTH_COMPILE_LOCATION=$M/$1/comp"; }
env $(E k) UNSLOTH_TRITON_FAST_LAUNCH=0 timeout 300 python -u $here/kern.py > $out/kern.log 2>&1; grep -hE '^KERN|Error' $out/kern.log | tail -16
for a in llama qwen3 gemma3 qwen35; do
  env $(E f) UNSLOTH_COMPILE_DISABLE=1 timeout 260 python -u $here/step.py $a float32 ref $M > $out/$a.ref.log 2>&1; grep -h '^RR5' $out/$a.ref.log || tail -2 $out/$a.ref.log | cut -c1-300
  for r in "0 cut1" "1 new1" "1 new2" "0 cut2"; do set -- $r; env $(E e$1) UNSLOTH_COMPILE_DISABLE=1 UNSLOTH_TRITON_BF16_PRODUCT_FIX=$1 timeout 260 python -u $here/step.py $a bfloat16 $2 $M > $out/$a.$2.log 2>&1; grep -h '^RR5' $out/$a.$2.log || tail -2 $out/$a.$2.log | cut -c1-300; done
  env $(E f) timeout 200 python -u $here/infer.py $a float32 ref $M > $out/i_$a.ref.log 2>&1 || tail -2 $out/i_$a.ref.log
  for r in "0 cut" "1 rounded"; do set -- $r; env $(E i$1) UNSLOTH_TRITON_BF16_PRODUCT_FIX=$1 timeout 200 python -u $here/infer.py $a bfloat16 $2 $M > $out/i_$a.$2.log 2>&1; grep -h '^INFER' $out/i_$a.$2.log || tail -2 $out/i_$a.$2.log | cut -c1-300; done
done; echo RR6DONE; exit 0

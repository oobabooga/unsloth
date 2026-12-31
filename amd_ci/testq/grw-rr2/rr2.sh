# bf16 products of Triton's kernels on gfx1151: cut off or rounded, which kernels have them, error and time of the rope kernels, tests
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); export CORE_TESTS=$CORE/tests STUDIO_BACKEND=$CORE/studio/backend; echo "CORE $CORE"
mkdir -p $M/pyt $M/zoo; tar xzf $here/pytest.tgz -C $M/pyt; tar xzf $here/slog.tgz -C $M/pyt; tar xzf $here/zootests.tgz -C $M/zoo; export PYTHONPATH=$M/pyt:$here:${PYTHONPATH:-}
C(){ mkdir -p $M/$1/dot; echo "TORCHINDUCTOR_CACHE_DIR=$M/$1/ind TRITON_CACHE_DIR=$M/$1/tri UNSLOTH_COMPILE_LOCATION=$M/$1/comp DOT_OUT=$M/$1/dot"; }
S(){ python - $M/$1/dot $1 <<'P'
import glob, sys, collections
T = collections.OrderedDict()
for f in glob.glob(sys.argv[1] + "/*.txt"):
    for l in open(f): n, b, w, m = l.split(); t = T.setdefault(n, [0, 0, 0]); t[0] += int(b); t[1] += int(w); t[2] = max(t[2], int(m))
print("SCAN", sys.argv[2], "kernels", len(T), "with cut off products", sum(t[1] > 0 for t in T.values()), {n: tuple(t) for n, t in T.items() if t[1]}); print("NAMES", sys.argv[2], " ".join(T))
P
}
cd $M; env $(C a) python -u $here/mul.py 2>&1 | grep -E '^MUL|Error' ; for i in 1 2 3; do env $(C a) python -u $here/err.py 2>&1 | grep -E '^(ROPE|fast_rope|qk_norm)|Error' | cut -c1-300; done
python $here/make.py $M/small q3 b16 small > $out/make1.log 2>&1; grep -h MADE $out/make1.log; env $(C train) REP=3 timeout 200 python -u $here/withplug.py dotplug $here/crash.py $M/small x > $out/train.log 2>&1; echo "== train rc $? $(grep -hE '^(OKAY|DIED|FAULT)' $out/train.log | tail -1 | cut -c1-140)"; S train
t(){ n=$1; l=$2; d=$3; shift 3; ( cd $d; env $(C $n) timeout $l python -m pytest -q -o addopts= -p dotplug -p no:cacheprovider "$@" > $out/$n.log 2>&1 < /dev/null ); echo "== $n rc $? at $SECONDS s $(tail -1 $out/$n.log | cut -c1-200)"; S $n; grep -E '^FAILED|^ERROR' $out/$n.log | cut -c1-230 | head -40; }
t rope 400 $CORE_TESTS test_decode_fused_rope.py test_qk_norm_rope.py test_rope_bf16_fma.py test_rope_kernel_layouts.py test_rope_sequence_tables.py
cd $CORE_TESTS; L=$(grep -lE 'unsloth\.kernels|unsloth/kernels' test_*.py | grep -E 'nf4|gemv|gemm|lora|dora|rms|norm|swiglu|mlp|attention|moe|expert|int8|fp8|adam|embedding|loss|ce_|decode|conv' | grep -vE 'gloo|nccl|mlx|cpu|rope' | head -70); echo "FILES $(echo $L | wc -w)"
t core 700 $CORE_TESTS -x --maxfail=60 $L
t zoo 300 $M/zoo/tests $(cd $M/zoo/tests; ls test_moe_grouped*.py test_moe_triton*.py test_forward_native*.py)
export PYTHONPATH=$STUDIO_BACKEND:$PYTHONPATH UNSLOTH_IS_PRESENT=1; t studio 420 $STUDIO_BACKEND/tests --noconftest test_diffusion_rocm_fused.py test_diffusion_rocm_triton_conv3d.py test_diffusion_vae_fused.py test_video_wan_fused_rocm.py test_diffusion_int8_fused.py test_h3_qk_rope_exact.py test_diffusion_int8_attention_rocm.py test_diffusion_qwenimage21_qkrope.py
echo RR2DONE; exit 0

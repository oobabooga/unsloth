# Studio's own picture and video kernels on gfx1151, base against branch: unsafe pairs in the machine code that ran, then wrong numbers of the unrepaired code
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out/dual; M=$(mktemp -d); export HF_HUB_OFFLINE=1 UNSLOTH_IS_PRESENT=1
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); export STUDIO_BACKEND=$CORE/studio/backend; echo "CORE $CORE"; ls -d $STUDIO_BACKEND || exit 1
python -c "import torch, triton; print('VERSIONS', torch.__version__, triton.__version__, torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName)"
mkdir -p $M/pyt; tar xzf $here/pytest.tgz -C $M/pyt; tar xzf $here/slog.tgz -C $M/pyt; export PYTHONPATH=$M/pyt:$here:$STUDIO_BACKEND:${PYTHONPATH:-}; python -m pytest --version
E(){ echo "TORCHINDUCTOR_CACHE_DIR=$M/$1/ind TRITON_CACHE_DIR=$M/$1/tri UNSLOTH_COMPILE_LOCATION=$M/$1/comp"; }
( cd $M; env $(E comp) python -u $here/compiled.py > $out/compiled.log 2>&1 ); grep -E '^GUARD|^COMPILED|Error' $out/compiled.log | cut -c1-300; python $here/scan.py $M/comp $CORE/unsloth/_triton_dual_issue.py
T="test_diffusion_rocm_fused.py test_diffusion_rocm_triton_conv3d.py test_diffusion_vae_fused.py test_video_wan_fused_rocm.py test_diffusion_int8_fused.py test_diffusion_vae_winograd.py test_diffusion_vae_strips.py test_diffusion_te_fp32.py test_video_minimax_h3_vae.py test_diffusion_qwenimage21_qkrope.py test_h3_qk_rope_exact.py test_diffusion_rdna_klein_gfx1151_gpu.py test_diffusion_int8_attention_rocm.py test_diffusion_int8_gemm.py"
t(){ n=$1; p=$2; shift 2; ( cd $STUDIO_BACKEND/tests; env $(E $n) timeout $LIM python -m pytest -q -o addopts= -s -p $p -p no:cacheprovider --noconftest "$@" > $out/$n.log 2>&1 < /dev/null ); echo "== $n rc $? at $SECONDS s $(tail -1 $out/$n.log | cut -c1-200)"; grep -hE "^GUARD|^FAILED|^ERROR|FAULT|illegal memory" $out/$n.log | sort -u | head -${H:-25} | cut -c1-220; }
LIM=420 t tests studioplug $T; python $here/scan.py $M/tests $CORE/unsloth/_triton_dual_issue.py
case $CORE in *states/head*) LIM=420 H=5 DUAL_OUT=$out/dual t dual dualplug $T; cat $out/dual/*.txt | python -c "
import json, sys
for l in sys.stdin:
    d = json.loads(l[5:])
    if d['pairs']: print('KERNEL', d['name'], {k: v for k, v in d.items() if k not in ('name', 'note')}, d['note'][:160] if d['wrong_runs'] else '')
";; esac
echo RS1DONE; exit 0

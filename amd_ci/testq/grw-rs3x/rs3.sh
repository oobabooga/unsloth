# what the repair of the unsafe dual instructions costs Studio's picture kernels on gfx1151
set -u; here=$(cd "$(dirname "$0")" && pwd); out=${TESTQ_OUT:-$PWD/out}; mkdir -p $out; M=$(mktemp -d); export HF_HUB_OFFLINE=1 UNSLOTH_IS_PRESENT=1 TRITON_CACHE_DIR=$M/tri TORCHINDUCTOR_CACHE_DIR=$M/ind
CORE=$(python -c "import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec('unsloth').origin)))"); export STUDIO_BACKEND=$CORE/studio/backend; echo "CORE $CORE"
case $CORE in *states/head*) ;; *) echo "base arm: nothing to time"; echo RS3DONE; exit 0;; esac
mkdir -p $M/pyt; tar xzf $here/slog.tgz -C $M/pyt; export PYTHONPATH=$M/pyt:$STUDIO_BACKEND:${PYTHONPATH:-}
python -c "import diffusers; print('DIFFUSERS', diffusers.__version__)" 2>&1 | tail -1
timeout 1000 python -u $here/cost.py 2>&1 | grep -vE 'Warning|warn' | tee $out/cost.log | cut -c1-600; echo RS3DONE; exit 0

# every script on both commits, with the Python of the installed Studio
W="$AMD_CI_WORK"; X="$GITHUB_WORKSPACE/ui/ex"; PY="$W/studio/unsloth_studio/bin/python"; cd "$W/tree"
uv pip install -q --python "$PY" pytest || "$PY" -m pip install -q pytest
"$PY" -c "import torch;print('TORCH',torch.__version__,torch.backends.mkl.is_available())"; nproc; uptime
while read -r n b a; do [ -f "$X/ex_$n.py" ] || continue
  for r in 1 2; do for s in "before $b" "after $a"; do set -- $s; [ $r = 2 ] && [ $n != 25654 ] && [ $n != 26696 ] && continue
    git cat-file -e "$2^{commit}" || git fetch -q origin "$2"; git checkout -q --force --detach "$2" || continue
    echo "EX $n $1 ${2:0:10} round $r load $(cut -d' ' -f1 /proc/loadavg)"
    H="$W/exhome"; rm -rf "${W:?}/exhome"; mkdir -p "$H"; [ $n = 26148 ] && H="$W/studio"
    ( cd studio/backend; [ $n = 25618 ] && export OPENBLAS_NUM_THREADS=4; [ $n = 26148 ] || export HIP_VISIBLE_DEVICES=-1
      PYTHONWARNINGS=ignore UNSLOTH_STUDIO_HOME="$H" HF_HOME="$W/hf" timeout 300 "$PY" -c "import sys,runpy; sys.path.insert(0,'.'); runpy.run_path('$X/ex_$n.py',run_name='__main__')" < /dev/null 2>&1 | grep -v "\[info \|Warning" | tail -15 | sed 's/^/EXOUT /'; echo "EXOUT exit ${PIPESTATUS[0]}" )
  done; done
done < "$X/refs"

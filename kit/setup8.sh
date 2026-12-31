#!/bin/bash
log() { echo "[$(date -u +%T)] $*"; }
O=$F8/out; mkdir -p $F8/bins; cd $F8
. $F8/kit/VERS   # the one place for the versions
get() { # NAME URL SHA|-
  [ -e $F8/bins/$1/OK ] && return 0; local t=$F8/dl_$1 h d; rm -rf "${F8:?}/dl_$1"; mkdir -p $t
  curl -sSfL --retry 4 -o $t/a.tgz "$2" || { log "download failed $2"; return 1; }; h=$(sha256sum $t/a.tgz | cut -d' ' -f1); echo "$h $2" >> $O/bin_sha.txt
  [ "$3" = - ] || [ $h = "$3" ] || { log "SHA WRONG $1 $h"; return 1; }
  tar xzf $t/a.tgz -C $t && rm $t/a.tgz; d=$(dirname "$(find $t -name llama-server -type f | head -1)"); rm -rf "${F8:?}/bins/$1"; mv "$d" $F8/bins/$1; rm -rf "${F8:?}/dl_$1"; touch $F8/bins/$1/OK; }
if [ $KIND = amd ]; then
  get u https://github.com/unslothai/llama.cpp/releases/download/$UT/app-$UT-linux-x64-rocm-$FAM.tar.gz $([ $FAM = gfx120X ] && echo 789043ffcef410dc34bb9db6d146639effa908bbe7ace60b20e7651dd2c0a184 || echo -)
  get uvk https://github.com/unslothai/llama.cpp/releases/download/$UT/app-$UT-linux-x64-vulkan.tar.gz 3b09c16ab33a6b521cd5f038717dd55e2a7f199a725202ea191500221bcd1e40; echo $UT > $F8/bins/uvk/PKG_TAG
  get l https://github.com/ggml-org/llama.cpp/releases/download/$LT/llama-$LT-bin-ubuntu-vulkan-x64.tar.gz -
else   # rented box: lean.py has unpacked the published archives below udl/; elsewhere (Colab) they are fetched here
  DR=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1); CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .); [ $CC -ge 90 ] && UF=cuda13-newer || UF=cuda13-older; [ $DR -ge 595 ] && LC=13.5 || LC=12.8
  far() { [ -e $F8/bins/$1/OK ] || [ -n "$(find $F8/udl/$1 -name llama-server 2>/dev/null)" ] && return 0; mkdir -p $F8/udl/$1; shift; local d=$1 u; shift; for u in "$@"; do curl -sSfL --retry 4 -o $F8/a.tgz $u && echo "$(sha256sum $F8/a.tgz | cut -d' ' -f1) $u" >> $O/bin_sha.txt && tar xzf $F8/a.tgz -C $d || log "download failed $u"; rm -f $F8/a.tgz; done; }
  far u $F8/udl/u https://github.com/unslothai/llama.cpp/releases/download/$UT/app-$UT-linux-x64-$UF.tar.gz
  far l $F8/udl/l https://github.com/ggml-org/llama.cpp/releases/download/$LT/llama-$LT-bin-ubuntu-cuda-$LC-x64.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/$LT/cudart-llama-$LT-bin-ubuntu-cuda-$LC-x64.tar.gz
  [ -n "$UN" ] && far un $F8/udl/un https://github.com/unslothai/llama.cpp/releases/download/$UN/app-$UN-linux-x64-$UF.tar.gz
  for n in u l ${UN:+un}; do [ -e bins/$n/OK ] && continue; d=$(dirname "$(find $F8/udl/$n -name llama-server -type f | head -1)"); rm -rf "${F8:?}/bins/$n"; mv "$d" bins/$n; for f in $(find $F8/udl/$n -name '*.so*'); do mv -n $f bins/$n/; done; chmod +x bins/$n/llama-*; touch bins/$n/OK; done
fi
echo $UT > $F8/bins/u/PKG_TAG; echo $LT > $F8/bins/l/TAG; [ -d $F8/bins/un ] && echo $UN > $F8/bins/un/PKG_TAG
for n in u l ${UN:+un}; do [ -s $O/help_$n.txt ] || { export LD_LIBRARY_PATH=$F8/bins/$n; $F8/bins/$n/llama-server --version > $O/version_$n.txt 2>&1; $F8/bins/$n/llama-server --list-devices >> $O/version_$n.txt 2>&1; $F8/bins/$n/llama-server --help > $O/help_$n.txt 2>&1; unset LD_LIBRARY_PATH; log "$n: $(grep -m1 ^version $O/version_$n.txt) | $(grep -E '(ROCm|Vulkan|CUDA)0' $O/version_$n.txt | head -1)"; }; done
{ lscpu; nproc; free -g; echo "cpu.max $(cat /sys/fs/cgroup/cpu.max)"; } > $O/host.txt 2>&1
export UV_INSTALL_DIR=$F8/uvbin UV_CACHE_DIR=$F8/uvcache UV_PYTHON_INSTALL_DIR=$F8/uvpy; UV=$F8/uvbin/uv
if [ ! -e $F8/venv_cap/OK ]; then curl -LsSf https://astral.sh/uv/0.13.5/install.sh | sh > $O/uv.log 2>&1; $UV venv -q -p 3.12 $F8/venv_cap
  if [ $KIND = amd ]; then $UV pip install -q --python $F8/venv_cap/bin/python --index-url https://pypi.org/simple --extra-index-url https://repo.amd.com/rocm/whl/$FAM$([ $FAM = gfx1151 ] || echo -all)/ torch > $O/torch.log 2>&1
  else $UV pip install -q --python $F8/venv_cap/bin/python torch > $O/torch.log 2>&1; fi
  $UV pip install -q --python $F8/venv_cap/bin/python fastapi pydantic structlog "huggingface_hub>=1.32" psutil gguf json5 jinja2 httpx packaging typer cryptography pyjwt python-multipart uvicorn > $O/capdeps.log 2>&1 && touch $F8/venv_cap/OK
  $F8/venv_cap/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))" > $O/torch_check.txt 2>&1; log "torch $(tail -1 $O/torch_check.txt)"; fi
studio() { local D=$F8/$1 C=$2 I=$O/capimport${3:-}.txt i X; [ "$(cat $D/COMMIT_OK 2>/dev/null)" != $C ] || return 0; rm -rf "${F8:?}/${1:?}"; mkdir -p $D; ( cd $D && git init -q . && git fetch -q --depth 1 https://github.com/unslothai/unsloth $C && git checkout -q FETCH_HEAD ) || log "STUDIO CHECKOUT FAILED $C"
  for i in $(seq 20); do timeout 300 $F8/venv_cap/bin/python -c "import sys; sys.path.insert(0, '$D/studio/backend'); from core.inference import llama_cpp; from routes import inference; print('IMPORT_OK')" > $I 2>&1; grep -q IMPORT_OK $I && { echo $C > $D/COMMIT_OK; break; }
    X=$(grep -o "No module named '[A-Za-z0-9_]*" $I | tail -1 | cut -d"'" -f2); [ -n "$X" ] || break; case $X in yaml) X=pyyaml;; jwt) X=pyjwt;; PIL) X=pillow;; dotenv) X=python-dotenv;; multipart) X=python-multipart;; sklearn) X=scikit-learn;; esac
    $UV pip install -q --python $F8/venv_cap/bin/python $X >> $O/capdeps.log 2>&1 || break; done
  log "Studio $C import: $(tail -1 $I | cut -c1-200)"; }
studio unsloth $(cat $F8/kit/STUDIO_COMMIT); studio unsloth_m $(cat $F8/kit/STUDIO_MERGED) _m   # the second one plans only the riders marked "merged"
if [ ! -x $F8/shome/.local/bin/strata ]; then ( export HOME=$F8/shome; mkdir -p $HOME/strata && cd $HOME/strata && B=https://github.com/Niko1221/Strata/releases/download/$SV && curl -fsSL --retry 3 -o install.sh $B/install.sh && curl -fsSL --retry 3 -o SUMS $B/SHA256SUMS.txt && grep -q "$(sha256sum install.sh | cut -d' ' -f1)" SUMS && STRATA_FEED=$B timeout 1500 sh install.sh < /dev/null > $O/strata_install.log 2>&1
  log "strata install rc=$? $($HOME/.local/bin/strata --version 2>&1 | tail -1)" ); fi

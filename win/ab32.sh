#!/bin/bash
# ab32.sh DIR VARIANT THREADS PAIRS MODEL OUT [LIMIT] : llama-server of DIR/old and DIR/new (each a folder with all libraries) in turn, same start, own free port. Prints load, reply time, rc, text and what the threads did when a reply is late
set -u; D=$1 V=$2 T=$3 N=$4 M=$5 O=$6 L=${7:-1500}; mkdir -p $O; echo "HOST $(lscpu | grep -E 'Model name' | sed 's/.*: *//' | head -1) cpus $(nproc) cores $(lscpu -p=core | grep -v '#' | sort -u | wc -l) load $(cut -d' ' -f1-3 /proc/loadavg) nice $(nice)"
grep -o -m1 -w 'avx512_vbmi2' /proc/cpuinfo || { echo "VOID: this processor cannot run the icelake library"; exit 3; }
for a in old new; do mkdir -p $O/$a; for f in $D/$a/*; do case $(basename $f) in libggml-cpu-*|llama-server) ;; *) cp -a $f $O/$a/;; esac; done; cp -L $D/$a/libggml-cpu-$V.so $D/$a/llama-server $O/$a/; echo "ARM $a $(sha256sum $O/$a/libggml-cpu-$V.so | cut -c1-16)"; done
[ -x $O/old/llama-server ] && [ -x $O/new/llama-server ] || { echo "VOID: an arm is empty"; exit 3; }
one(){ local a=$1 i=$2 port S h=no k r rc t0 t1 t2; port=$(python3 -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1])"); t0=$(date +%s%N)
 MALLOC_PERTURB_=$((165*(i%2))) LD_LIBRARY_PATH=$O/$a CUDA_VISIBLE_DEVICES= timeout $((L*2)) $O/$a/llama-server -m $M -ngl 0 -t $T -c 2048 --port $port > $O/log.$a.$i 2>&1 & S=$!
 for k in $(seq 2400); do curl -s localhost:$port/health | grep -q ok && { h=yes; break; }; kill -0 $S 2>/dev/null || break; sleep .25; done; t1=$(date +%s%N); l=$(cut -d' ' -f1 /proc/loadavg)
 r=$(curl -s -m $L localhost:$port/completion -d '{"prompt":"The three states of water are","n_predict":32,"temperature":0}' | python3 -c "import json,sys; d=json.load(sys.stdin); print('%.2f tokens/s '%d['timings']['predicted_per_second']+repr(d['content'][:70]))" 2>/dev/null); t2=$(date +%s%N); kill $S 2>/dev/null; wait $S 2>/dev/null; rc=$?
 echo "START $V $T threads pair $i $a: health $h $(( (t1-t0)/1000000 )) ms, reply $(( (t2-t1)/1000000 )) ms, rc $rc, load $l: ${r:-NO REPLY}"; }
for i in $(seq $N); do if [ $((i%2)) = 1 ]; then one old $i; one new $i; else one new $i; one old $i; fi; done > >(tee $O/res.txt); sleep 1
for a in old new; do echo "ARM $a: $(grep " $a:" $O/res.txt | grep -vc 'NO REPLY') of $(grep -c " $a:" $O/res.txt) replied, reply times ms: $(grep " $a:" $O/res.txt | sed 's/.*reply \([0-9]*\) ms.*/\1/' | sort -n | tr '\n' ' ')"; done; echo "TEXTS $(grep -o "'.*'" $O/res.txt | sort | uniq -c | tr '\n' ';')"; echo "AB32 DONE"

#!/usr/bin/env bash
# Pull the published unsloth/unsloth-rocm images by digest, run the workflow's smoke test,
# then boot :studio, load a public GGUF and get one chat completion. No token on the box.
set +e
OUT="$AMD_CI_WORK/out"; mkdir -p "$OUT"
BASE_REF="docker.io/unsloth/unsloth-rocm@${BASE_DIGEST}"
STUDIO_REF="docker.io/unsloth/unsloth-rocm@${STUDIO_DIGEST}"
HFC="$AMD_CI_WORK/hf"; mkdir -p "$HFC"; chmod 777 "$HFC"
rc_all=0

echo "=== docker ==="
docker version --format '{{.Server.Version}}' ; docker info 2>&1 | grep -E 'Docker Root Dir|Storage Driver|Total Memory|CPUs'
df -h "$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /)" | tail -1
id; ls -l /dev/kfd /dev/dri

FLAGS=(--device /dev/kfd --device /dev/dri)
for g in video render; do
    gid="$(getent group "$g" | cut -d: -f3)" || gid=""
    [ -n "$gid" ] && FLAGS+=(--group-add "$gid")
done
echo "GPU flags: ${FLAGS[*]}"

echo "=== pull studio (contains the base layers) ==="
t0=$(date +%s)
docker pull -q "$STUDIO_REF"; echo "pull studio rc=$? $(( $(date +%s) - t0 )) s"
t0=$(date +%s)
docker pull -q "$BASE_REF"; echo "pull base rc=$? $(( $(date +%s) - t0 )) s"
docker image inspect --format '{{.Id}} {{.RepoDigests}} {{.Size}}' "$BASE_REF" "$STUDIO_REF"
docker run --rm --entrypoint cat "$BASE_REF" /etc/unsloth-rocm-build

echo "=== smoke_test_rocm.py on the base digest (as the workflow runs it) ==="
docker run --rm "${FLAGS[@]}" --ipc=host -v "$HFC":/workspace/.cache/huggingface "$BASE_REF" \
    python /workspace/smoke_test_rocm.py 2>&1 | tee "$OUT/smoke_test_rocm.log"
SMOKE_RC=${PIPESTATUS[0]}
echo "SMOKE_RC=$SMOKE_RC"; [ "$SMOKE_RC" = 0 ] || rc_all=1

echo "=== Studio on the studio digest ==="
PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
PW=$(python3 -c 'import secrets;print(secrets.token_urlsafe(18))')
CID=$(docker run -d "${FLAGS[@]}" --ipc=host -p 127.0.0.1:${PORT}:8000 \
      -e UNSLOTH_STUDIO_PASSWORD="$PW" -v "$HFC":/workspace/.cache/huggingface "$STUDIO_REF")
echo "CID=$CID port=$PORT"
echo "$CID" > "$OUT/cid"
python3 -u dockrocm/studio_chat.py "http://127.0.0.1:${PORT}" "$PW" "$OUT/studio_chat.json" 2>&1 | tee "$OUT/studio_chat.log"
CHAT_RC=${PIPESTATUS[0]}
echo "CHAT_RC=$CHAT_RC"; [ "$CHAT_RC" = 0 ] || rc_all=1

echo "=== GPU evidence ==="
docker exec "$CID" bash -c 'ps -eo pid,args | grep -E "[l]lama-server" | cut -c1-600' | tee "$OUT/llama_ps.txt"
docker exec "$CID" bash -c 'find / -xdev \( -name "llama-*.log" -o -name "llama_server*.log" \) 2>/dev/null | head' | tee "$OUT/llama_logs.txt"
for f in $(cat "$OUT/llama_logs.txt"); do
    docker exec "$CID" cat "$f" > "$OUT/$(basename "$f")" 2>/dev/null
done
grep -h -E 'ggml_vulkan|Vulkan|ROCm|offload|model buffer size|KV buffer|using device|llama_model_load_from_file_impl|gfx|Radeon|RADV' "$OUT"/llama*.log 2>/dev/null | head -60
docker exec "$CID" bash -c 'command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>&1 | grep -E "deviceName|driverName|apiVersion" | head; ls /opt/unsloth-studio 2>/dev/null'
(command -v amd-smi >/dev/null && amd-smi metric -m 2>&1 | head -30) || (command -v rocm-smi >/dev/null && rocm-smi --showmeminfo vram 2>&1 | head -20)
cat /sys/class/drm/card*/device/mem_info_vram_used /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null
docker logs --tail 150 "$CID" > "$OUT/studio_docker.log" 2>&1
grep -v -i -E 'password|token' "$OUT/studio_docker.log" | tail -60

docker rm -f "$CID" >/dev/null
# root-owned cache files from the containers: remove them as root so the runner can reclaim RUNNER_TEMP
docker run --rm -v "$HFC":/x --entrypoint bash "$BASE_REF" -c "rm -rf /x/* /x/.[!.]*"
docker rmi "$STUDIO_REF" "$BASE_REF" >/dev/null 2>&1
echo "=== RESULT smoke=$SMOKE_RC chat=$CHAT_RC ==="
exit $rc_all

#!/bin/bash
# as user daniel inside the container: X server, Unsloth, Claude Desktop on Qwen4, pictures
export HOME=/home/daniel USER=daniel LOGNAME=daniel LANG=C.UTF-8 DISPLAY=:77 PATH=/usr/local/bin:/home/daniel/.local/bin:/usr/bin:/bin UNSLOTH_NO_TORCH=1 UNSLOTH_SKIP_AUTOSTART=1
cd "$HOME"; say() { echo "LIVE $(date +%T) $*"; }
Xvfb :77 -screen 0 2400x1600x24 -nolisten tcp -extension GLX > /out/xvfb.log 2>&1 &
sleep 2; python3 -I /files/xdrive_ws162.py > /out/xdrive.log 2>&1 &
curl -fsSL https://unsloth.ai/install.sh | sh > /out/install.log 2>&1; say "install rc $? $(unsloth --version 2>&1 | tail -1)"
P=$HOME/.unsloth/studio/unsloth_studio/bin/python; S=$(dirname "$($P -I -c 'import unsloth_cli; print(unsloth_cli.__path__[0])')")
git clone -q --depth 1 https://github.com/unslothai/unsloth "$HOME/src" && git -C "$HOME/src" apply /files/fix_ws162.patch; say "fix applied rc $?"
for d in unsloth unsloth_cli studio/backend; do cp -r "$HOME/src/$d/." "$S/$d/"; done; grep -c autoModeEnabled "$S/studio/backend/utils/claude_desktop.py"
nohup unsloth studio -H 127.0.0.1 -p 8888 > /out/server.log 2>&1 &
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8888/api/health > /dev/null && break; sleep 1; done; say "server up after ${i}s"
mkdir -p .claude .codex; echo '{"model": "opus"}' > .claude/settings.json; echo 'model = "gpt-5.6"' > .codex/config.toml
sha256sum .claude/settings.json .codex/config.toml > /out/before.sha
env --default-signal=INT unsloth start claude --app --model "$MODEL" --context-length 65536 < /dev/null > /out/start.log 2>&1 &
S=$!; for i in $(seq 1 900); do grep -q "until this command exits" /out/start.log && break; ps -p $S > /dev/null || break; sleep 4; done
say "start: $(tail -c 500 /out/start.log | sed 's/sk-[A-Za-z0-9_-]*/sk-***/g')"
g() { curl -s --max-time 30 "http://127.0.0.1:9444/$1" > /dev/null; }; shot() { g "shot?f=/out/$1.png"; }
click() { g "click?x=$(($1*2))&y=$(($2*2))"; sleep 1; }
sleep 40; python3 -I /files/onboard_ws162.py "$PROMPT" 2>&1
find / -name primes.py -not -path "/proc/*" 2>/dev/null | while read f; do say "file $f"; head -c 600 "$f"; done
say "app processes $(pgrep -xc claude-desktop)"; grep -o '"path": "/v1[^"]*"' /out/server.log | sort | uniq -c
grep -i "vulkan\|rocm\|offload" /out/server.log | head -5 | cut -c1-300
cat .config/Claude-3p/configLibrary/_meta.json 2>/dev/null; kill -s INT $S; sleep 8; pkill -x claude-desktop; for i in $(seq 1 45); do [ -n "$(ls .config/Claude-3p/configLibrary 2>/dev/null)" ] || break; sleep 2; done
say "after the stop: profiles [$(ls .config/Claude-3p/configLibrary 2>/dev/null)], $(tail -c 200 /out/start.log)"; sha256sum -c /out/before.sha

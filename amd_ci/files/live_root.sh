#!/bin/bash
# root inside the container: packages, then the user part
export DEBIAN_FRONTEND=noninteractive; set -x
apt-get update -qq && apt-get install -y -qq curl ca-certificates git xvfb x11-utils procps python3 python3-xlib python3-pil tesseract-ocr fonts-ubuntu fonts-noto-color-emoji mesa-vulkan-drivers libvulkan1 dbus-x11 libgomp1 > /out/apt.log 2>&1; tail -n 2 /out/apt.log
curl -fsSLo /usr/share/keyrings/claude-desktop-archive-keyring.asc https://downloads.claude.ai/claude-desktop/key.asc
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/claude-desktop-archive-keyring.asc] https://downloads.claude.ai/claude-desktop/apt/stable stable main" > /etc/apt/sources.list.d/claude-desktop.list
apt-get update -qq && apt-get install -y -qq claude-desktop >> /out/apt.log 2>&1; tail -n 2 /out/apt.log; dpkg -s claude-desktop | grep Version
cat > /etc/fonts/local.conf <<'F'
<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig><alias binding="strong"><family>sans-serif</family><prefer><family>Ubuntu</family></prefer></alias><alias binding="strong"><family>system-ui</family><prefer><family>Ubuntu</family></prefer></alias></fontconfig>
F
printf '#!/bin/sh\nexec /usr/bin/claude-desktop --no-sandbox --disable-gpu --force-device-scale-factor=2 "$@"\n' > /usr/local/bin/claude-desktop; chmod +x /usr/local/bin/claude-desktop
useradd -m daniel
for d in /dev/kfd /dev/dri/renderD*; do n=$(stat -c %g "$d"); getent group "$n" > /dev/null || groupadd -g "$n" "g$n"; usermod -aG "$(getent group "$n" | cut -d: -f1)" daniel; done
chmod 777 /out; runuser -u daniel -w MODEL,PROMPT -- env MODEL="$MODEL" PROMPT="$PROMPT" bash /files/live_user.sh; chmod -R a+rwX /out

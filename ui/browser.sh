set -euo pipefail
W="$AMD_CI_WORK"; export PLAYWRIGHT_BROWSERS_PATH="$W/pw"
export UV_EXTRA_INDEX_URL="https://pypi.org/simple"
uv venv "$W/pwenv" || python3 -m venv "$W/pwenv"
uv pip install --python "$W/pwenv/bin/python" playwright httpx pillow huggingface_hub || "$W/pwenv/bin/python" -m pip install playwright httpx pillow huggingface_hub
"$W/pwenv/bin/python" -m playwright install chromium --only-shell
S=$(find "$W/pw" -type f \( -name chrome-headless-shell -o -name headless_shell \) | head -1); echo "shell: $S"
LIBS="$W/libs"; mkdir -p "$LIBS/debs"
if ldd "$S" | grep "not found"; then
  cd "$LIBS/debs"
  for p in libnss3 libnspr4 libatk1.0-0t64 libatk-bridge2.0-0t64 libatspi2.0-0t64 libatk1.0-0 libatk-bridge2.0-0 libatspi2.0-0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libxrender1 libxext6 libx11-6 libxcb1 libxau6 libxdmcp6 libxi6 libgbm1 libxkbcommon0 libasound2t64 libasound2 libcups2t64 libcups2 libpango-1.0-0 libcairo2 libdrm2 libavahi-client3 libavahi-common3 libdbus-1-3 libfontconfig1 libfreetype6 fonts-dejavu-core; do
    apt-get download "$p" >/dev/null 2>&1 || echo "no $p"
  done
  for d in *.deb; do dpkg -x "$d" "$LIBS/root"; done
  L=$(find "$LIBS/root" -name '*.so*' -printf '%h\n' | sort -u | paste -sd:)
  echo "LD_LIBRARY_PATH=$L" >> "$W/pw.env"; export LD_LIBRARY_PATH="$L"
  ldd "$S" | grep "not found" && exit 1
fi
echo "PLAYWRIGHT_BROWSERS_PATH=$PLAYWRIGHT_BROWSERS_PATH" >> "$W/pw.env"
"$W/pwenv/bin/python" - <<'P'
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(); g = b.new_page(); g.set_content("<h1>hello</h1>"); print("chromium ok", len(g.screenshot())); b.close()
P

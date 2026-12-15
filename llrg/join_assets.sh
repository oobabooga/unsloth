#!/bin/bash
# re-join branch-shipped assets split under the 95 MB branch file limit (amd/stage.py --head-dir): X.part00, X.part01 ... -> X
D="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/assets}"
[ -d "$D" ] || exit 0
for p in "$D"/*.part00; do
  [ -e "$p" ] || continue
  f="${p%.part00}"
  [ -s "$f" ] || { cat "$f".part[0-9][0-9] > "$f.tmp" && mv "$f.tmp" "$f" && echo "joined $(basename "$f") $(stat -c %s "$f")"; }
done

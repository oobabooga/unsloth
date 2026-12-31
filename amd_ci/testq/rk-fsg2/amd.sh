# amd.sh: cells named in cells.txt, on gfx1151 (AMD CI); SITE = the package set of the other cards; 85 minutes at most
here=$(cd "$(dirname "$0")" && pwd); export SITE=1 LIM=600 ONLY="$(sed -n 2p $here/cells.txt)"; L3="$(sed -n 3p $here/cells.txt)"; [ -n "$L3" ] && export $L3; bash $here/run.sh "$(sed -n 1p $here/cells.txt)" 5100

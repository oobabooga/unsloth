"""Between-cell actions for the H3 video Windows INT8 race A/B (gfx1151 Windows).

argv: <cell tag> (or "end"). Before the first cell: start the host monitor. Before every cell: purge the standby list
so every fresh Studio process loads from the same host memory state (outputs/h3v_win_bimodal), then record memory.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3v_between as H  # noqa: E402


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "end"
    H.event(action = "before_cell", tag = tag)
    if tag == "end":
        open(H.MON + ".stop", "w").close()
        return 0
    if not os.path.exists(H.MON):
        H.start_monitor()
    H.purge_standby()
    time.sleep(20)  # let the monitor take a sample after the purge
    H.event(action = "ready", tag = tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

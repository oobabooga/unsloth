import os
from pathlib import Path
STUDIO_SRC = Path(os.environ["WS_SRC"]); STUDIO_BACKEND = STUDIO_SRC / "studio/backend"; STUDIO_PY = Path(os.environ["BENCH_STUDIO_PY"]); STUDIO_HOME = Path(os.environ["ROOT"]) / "home"; OUT = Path(os.environ["OUT"])
STUDIO_HOME.mkdir(parents=True, exist_ok=True)

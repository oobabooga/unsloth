import subprocess, threading
import numpy as np
from core.rag import vec_cache

rows = np.random.rand(200_000, 384).astype("float32")
store = vec_cache._Store.__new__(vec_cache._Store)
store.mat, store.rowids, store.ids = rows, np.arange(len(rows)), range(len(rows))
entry = type("Entry", (), {"n": len(rows), "store": store})()
def search():
    while True: vec_cache._search_entry(np, entry, rows[0], 5)
threading.Thread(target=search, daemon=True).start()
for n in range(100): subprocess.run(["true"], preexec_fn=lambda: None)
print("100 programs started while a search runs")

import time
from storage import rag_db

conn = rag_db.get_connection()
print("synchronous =", conn.execute("PRAGMA synchronous").fetchone()[0], "(2: every commit waits for the disk, 1: it does not)")
conn.execute("CREATE TABLE turns (text)")
start = time.perf_counter()
for n in range(700):  # 350 questions and answers, a transaction for each, as Studio stores them
    conn.execute("INSERT INTO turns VALUES (?)", ("word " * 100,))
    conn.commit()
print(f"700 commits: {time.perf_counter() - start:.2f} s")

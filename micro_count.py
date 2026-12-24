import glob, os, sqlite3
def kernels():
    n = 0
    for v in ("MIOPEN_CUSTOM_CACHE_DIR", "MIOPEN_USER_DB_PATH"):
        for f in glob.glob(os.environ[v] + "/**/*", recursive=True):
            if os.path.isfile(f):
                try:
                    c = sqlite3.connect(f)
                    for (t,) in c.execute("select name from sqlite_master where type='table'").fetchall(): n += c.execute(f"select count(*) from {t}").fetchone()[0]
                except Exception: pass
    return n

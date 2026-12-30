# R39r run c, rule set by main and written before the run (Dec 30 2026). The branch only drops cached model files and never takes RAM. A miss closes R39r for good.
F: memory full, change off. H: full of another model's files. G: full of another program's files. X: empty. W klein 4B, Q Qwen-Image-2.1. Medians over rounds; the first load of the job is left out.
- H against F: load + picture 1 at most 0.5 s slower; pictures 2 + 3 at least 8 % sooner on klein, at least 5 % on Qwen.
- All pictures of a prompt are pixel equal. X: no freeing at all.
- G against F (nothing gets worse): load + picture 1 at most 0.5 s slower, pictures 2 + 3 at most 3 % slower (F's own spread in run b).
- No line of the log says that RAM was taken (0 MiB).
- VOID: an arm is missing, a picture failed, F / G / H did not have the memory full (free < 1000 MiB before the load), or H logged no freeing.

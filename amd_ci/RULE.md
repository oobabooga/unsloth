# R39r2, rule written before the run (Dec 29 2026)
- VOID: an arm is missing, a picture failed, F or G did not have the memory full (free < 1000 MiB before the load), or G / H logged no freeing.
- MAIN's bar first (22:26): F against X, today with a full and an empty cache: a loss under 10 % on the later pictures of both models closes the row.
- PASS per model (median over rounds, first load of the job left out): G and H: load + picture 1 not slower than F (+0.5 s for the clock); pictures 2 and 3 together at least 8 % sooner than F; X: no freeing; all pictures of a prompt pixel equal.
- P is a side question: do pictures 2 and 3 reach X's seconds with the engine's buffers in host memory and nothing freed?

import time, torch
from core.rag import embeddings

text = "Passage: the harbour office opens at seven and closes when the last boat is in. " * 20
embeddings.encode([text])  # loads the model
print("torch", torch.__version__, "threads now:", torch.get_num_threads())
for size in (1, 1, 1, 64):
    start = time.perf_counter(); embeddings.encode([f"{n} {text}" for n in range(size)])
    print(f"{size} passage(s): {time.perf_counter() - start:.2f} s")

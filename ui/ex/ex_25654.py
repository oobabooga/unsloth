import time, torch
from core.rag import embeddings

print("torch", torch.__version__, "with MKL" if torch.backends.mkl.is_available() else "without MKL")
texts = [f"Passage {n}: the harbour office opens at {n % 12 + 1} and closes when the last boat is in." for n in range(256)]
embeddings.encode(texts[:4])  # loads the model
for round in range(3):
    start = time.perf_counter(); embeddings.encode(texts)
    print(f"{len(texts) / (time.perf_counter() - start):.0f} short texts per second")

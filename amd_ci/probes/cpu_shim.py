"""CPU dry runs only: the loader prints the card's name and memory, so give it one."""
import types, torch
P = types.SimpleNamespace(name = "cpu dry run", total_memory = 2**34, major = 8, minor = 9, multi_processor_count = 1)
if not torch.cuda.is_available():
    torch.cuda.get_device_properties = lambda *a, **k: P; torch.cuda.get_device_name = lambda *a, **k: P.name
    torch.cuda.mem_get_info = lambda *a, **k: (2**34, 2**34); torch.cuda.get_device_capability = lambda *a, **k: (8, 9); torch.cuda.memory_reserved = torch.cuda.max_memory_reserved = lambda *a, **k: 0

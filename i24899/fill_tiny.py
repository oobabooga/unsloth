# fill_tiny.py GGUFPY zero|fill IN OUT: big tensors are zeroed for shipping and refilled from a fixed seed (std 0.1) on the VM
import sys, shutil, zlib
sys.path.insert(0, sys.argv[1])
import numpy as np
from gguf import GGUFReader
shutil.copyfile(sys.argv[3], sys.argv[4])
r = GGUFReader(sys.argv[4], 'r+')
for t in r.tensors:
    if t.n_elements >= 2048 and t.tensor_type.name == 'F32':
        d = t.data
        d[...] = 0 if sys.argv[2] == 'zero' else np.random.default_rng(zlib.crc32(t.name.encode())).standard_normal(d.shape, np.float32)*0.1
r.data.flush()

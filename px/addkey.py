"""addkey.py IN OUT KEY UINT32: copy a GGUF file, add one uint32 key, keep every other key and every tensor byte."""
import hashlib, sys
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src, dst, key, val = sys.argv[1:5]; r = GGUFReader(src)
w = GGUFWriter(dst, arch=r.fields["general.architecture"].contents(), endianess=r.endianess)
for f in r.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF."): continue
    t = f.types[0]; w.add_key_value(f.name, f.contents(), t, f.types[-1] if t == GGUFValueType.ARRAY else None)
w.add_uint32(key, int(val))
for t in r.tensors: w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in r.tensors: w.write_tensor_data(t.data)
w.close()
h = lambda p: {t.name: (int(t.tensor_type), [int(x) for x in t.shape], hashlib.sha256(np.ascontiguousarray(t.data).tobytes()).hexdigest()) for t in GGUFReader(p).tensors}
a, b = h(src), h(dst); assert a == b, "tensors differ"; print("ADDKEY", key, val, len(a), "tensors identical")

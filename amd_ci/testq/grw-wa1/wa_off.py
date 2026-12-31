# pytest -p wa_off : the NF4 and GGUF GEMV with several rows per program, which Radeon avoids today
import unsloth
from unsloth.kernels import nf4_gemv as G; G._ROCM = False
from unsloth_zoo.gguf_kernels import ops as O; O._gemv_rows_max = lambda device = None: 8
print("WA_OFF", unsloth.__file__, flush = True)

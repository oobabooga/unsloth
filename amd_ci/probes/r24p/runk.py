"""python runk.py run.py ARGS: Studio's own run.py with torch's flash attention kernel off, so attention takes the other 16-bit kernel (memory efficient). The yardstick for "how much does another exact kernel change a clip"."""
import runpy, sys
import torch
torch.backends.cuda.enable_flash_sdp(False)
sys.argv = sys.argv[1:]; sys.path.insert(0, "."); print("R24P kernels: flash", torch.backends.cuda.flash_sdp_enabled(), "efficient", torch.backends.cuda.mem_efficient_sdp_enabled(), flush = True)
runpy.run_path(sys.argv[0], run_name = "__main__")

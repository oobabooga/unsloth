"""AMD CI, Radeon 8060S: the R9700's tiles against today's rule, and the LoRA inside them. Head arm only"""
import os, sys, runpy
import importlib.util as u
if u.find_spec("unsloth_zoo.rocm_expert_tiles") is None: print("base arm: nothing to do"); sys.exit(0)
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1"); from unsloth_zoo import rocm_expert_tiles as RT; RT._ARCHS += ("gfx1151",)
os.environ.update(ONLY = "Q4_K,MXFP4,Q8_0,Q5_K,Q6_K,IQ4_XS,IQ3_XXS,IQ2_XXS,Q4_0,Q5_1,nvfp4,mxfp4", CASES = "gemma_up,gemma_down,qwen4_up", ROWS = "4,24,96,384", PROCS = "0")
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [H + "/rcheck.py", os.path.join(os.environ["TESTQ_OUT"], "rcheck.json")]; sys.path.insert(0, H); runpy.run_path(H + "/rcheck.py", run_name = "__main__")

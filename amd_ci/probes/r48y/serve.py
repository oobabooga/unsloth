"""Studio's own server, with a video model and an image model said to be loaded (their real settings) and their renders answered at once: only what the chat model asks for is measured."""
import itertools, os, runpy, sys
sys.path.insert(0, os.getcwd())
import core.inference.generate_image_tool as g, core.inference.generate_video_tool as v, core.inference.media_chat_tools as m
from core.inference.diffusion_families import detect_family
from core.inference.video_families import _FAMILIES as VF, video_family_accepts_first_frame, video_family_limits
n = itertools.count(1); vf = next(f for f in VF if f.name == "ltx-2.5"); im = detect_family("black-forest-labs/FLUX.3-image-klein") or detect_family("black-forest-labs/FLUX.2-klein-4B")
VIDEO = {"loaded": True, "family": vf.name, "repo_id": "unsloth/LTX-2.5-GGUF", "prompt_hint": vf.prompt_hint, "supports_first_frame": video_family_accepts_first_frame(vf), "h3_task": None, "defaults": video_family_limits(vf)}
IMAGE = {"loaded": True, "family": im.name, "repo_id": im.base_repo, "prompt_hint": im.prompt_hint, "workflows": ["txt2img", "img2img", "edit", "reference"], "engine": "diffusers"}
m.media_chat_status = lambda task: VIDEO if task == "text-to-video" else IMAGE
def video(a, **k): i = next(n); return f"Generated a video (5s, {a.get('width') or 1280}x{a.get('height') or 704}, seed {i}) saved as generated-video-{i:08x}.mp4. Prompt: {str(a.get('prompt'))[:300]}"
def image(a, **k): i = next(n); return f"Generated a 1024x1024 image (seed {i}) and saved it as generated-image-{i:08x}.png. Prompt used: {str(a.get('prompt'))[:300]}"
def edit(a, **k): i = next(n); return f"Changed the picture into a 1024x1024 image (seed {i}) and saved it as generated-image-{i:08x}.png. Prompt used: {str(a.get('prompt'))[:300]}"
v.run_generate_video, g.run_generate_image, g.run_edit_picture = video, image, edit
print("SERVE video presets", VIDEO["defaults"].get("duration_presets"), VIDEO["defaults"].get("resolution_presets"), "first frame", VIDEO["supports_first_frame"], "image", im.name, flush = True)
sys.argv[0] = "run.py"; runpy.run_path("run.py", run_name = "__main__")

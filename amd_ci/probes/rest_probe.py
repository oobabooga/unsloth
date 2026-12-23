#!/usr/bin/env python3
"""Probe: the backend test files that the open cold start changes can reach, on one side, in a venv of its own with the CPU build of torch (as a PC without a card). Failures are compared by name in the criteria."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--out", required = True); p.add_argument("--checkout"); p.add_argument("--state"); a, _ = p.parse_known_args()
OUT = Path(a.out).resolve(); D = OUT.parent; B = Path(a.checkout).resolve() / "studio/backend"; V = D.parent / "restvenv"; PY = V / "bin/python"
FILES = ['test_decision_serving.py', 'test_diffusion_backend.py', 'test_diffusion_bnb_fp16_compute.py', 'test_diffusion_bnb_host_load.py', 'test_diffusion_compile_after_load.py', 'test_diffusion_compiling_thread.py', 'test_diffusion_early_probe_prewarm.py', 'test_diffusion_hosted_vae_pipeline.py', 'test_diffusion_ideogram4_6.py', 'test_diffusion_ideogram4_te_prequant.py', 'test_diffusion_load_settle_reuse.py', 'test_diffusion_minimax_h3_image.py', 'test_diffusion_multigpu.py', 'test_diffusion_multigpu_wiring.py', 'test_diffusion_native_prebuild.py', 'test_diffusion_native_w8a8_cuda.py', 'test_diffusion_native_w8a8_probe_persist.py', 'test_diffusion_native_w8a8_rdna.py', 'test_diffusion_native_w8a8_tma.py', 'test_diffusion_offload_prefetch.py', 'test_diffusion_pipeline_prequant.py', 'test_diffusion_prequant_cache_async.py', 'test_diffusion_probe_prewarm.py', 'test_diffusion_probe_prewarm_coverage.py', 'test_diffusion_probe_prewarm_rng.py', 'test_diffusion_probe_prewarm_unlisted.py', 'test_diffusion_rocm_failed_load_cleanup.py', 'test_diffusion_settle_gc.py', 'test_diffusion_small_host_prefetch.py', 'test_diffusion_step_graph_native_w8a8.py', 'test_group_offload_background_pin.py', 'test_mapped_release.py', 'test_mcp_tools_loading.py', 'test_media_family_assembler_offline.py', 'test_media_page_warm.py', 'test_native_audio.py', 'test_nvfp4_diffusion_flag.py', 'test_safetensors_pread.py', 'test_saved_image_metadata_precision_contract.py', 'test_video_backend.py', 'test_video_batch_resident_compile.py', 'test_video_ltx25.py', 'test_video_ltx25_batch_encode.py', 'test_video_ltx25_compact_conditioning.py', 'test_video_ltx25_denoise_price.py', 'test_video_ltx25_fp16_host.py', 'test_video_ltx25_fused_guidance.py', 'test_video_ltx25_fused_guidance_auto.py', 'test_video_ltx25_gguf.py', 'test_video_ltx25_lowram.py', 'test_video_ltx25_lowram_native_cache.py', 'test_video_ltx25_multigpu.py', 'test_video_ltx25_park_fit.py', 'test_video_ltx25_park_release.py', 'test_video_ltx25_pin_beside_worker.py', 'test_video_ltx25_prequant.py', 'test_video_ltx25_qk_rope.py', 'test_video_ltx25_shared_mapping.py', 'test_video_ltx25_sidecar_disk_message.py', 'test_video_ltx25_stg_gates.py', 'test_video_ltx25_stg_prefix.py', 'test_video_ltx25_te_bos.py', 'test_video_ltx25_te_embed_widen.py', 'test_video_ltx25_te_fit_host_table.py', 'test_video_ltx25_te_hosted.py', 'test_video_ltx25_te_int8.py', 'test_video_ltx25_te_own_copy.py', 'test_video_ltx25_te_own_partial.py', 'test_video_ltx25_te_prefetch.py', 'test_video_ltx25_te_rocm_bounce.py', 'test_video_ltx25_te_stop.py', 'test_video_ltx25_te_stream_fit.py', 'test_video_ltx25_te_stream_rows.py', 'test_video_multigpu_wiring.py', 'test_video_quantised_offload.py', 'test_video_wan5b_offline_auto.py', 'test_windows_encoder_place_first.py']
def sh(c, **k): t = time.time(); print("$", c[:200], flush = True); r = subprocess.run(c, shell = True, executable = "/bin/bash", **k).returncode; print("rc", r, f"{time.time() - t:.0f} s", flush = True); return r
os.environ["PATH"] = f"{Path.home()}/.local/bin:{Path.home()}/.cargo/bin:{Path(sys.executable).parent}:" + os.environ["PATH"]
bad = 0
if not (V / "ready").exists():
    if sh("command -v uv"):
        os.environ["PATH"] = f"{D.parent}/uvboot/bin:" + os.environ["PATH"]
        if sh(f"{sys.executable} -m venv {D.parent}/uvboot && {D.parent}/uvboot/bin/python -m pip install -q uv"): sh(f"curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR={D.parent}/uvboot/bin INSTALLER_NO_MODIFY_PATH=1 sh")
        sh("uv --version")
    q = B / "requirements"; I = f"uv pip install -q --python {PY}"
    bad = (sh(f"uv venv -q --python 3.12 {V}") or sh(f"{I} --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio") or sh(f"{PY} -c 'import torch; print(\"torch==\" + torch.__version__)' > {D}/c.txt") or
           sh(f"{I} -c {D}/c.txt -r {q}/no-torch-runtime.txt") or sh(f"{I} --no-deps -r {q}/extras-no-deps.txt") or sh(f"{I} -c {D}/c.txt -r {q}/studio.txt") or sh(f"{I} -c {D}/c.txt -r {q}/diffusers-pin.txt") or
           sh(f"{I} --no-deps torchao unsloth-zoo bitsandbytes") or sh(f"{I} pytest pytest-xdist pytest-asyncio pytest-timeout numpy pillow psutil imageio av soundfile"))
    if not bad: (V / "ready").write_text("1")
env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", HIP_VISIBLE_DEVICES = "", ROCR_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1", PYTHONPATH = "")
have = [f for f in FILES if (B / "tests" / f).exists()]; R = {"rc": bad, "files": len(have), "sum": []}; fails = []
def run(name, files, extra):
    log = D / f"{a.state}_{name}.log"
    sh(f"cd {B} && {PY} -m pytest -q -p no:cacheprovider -o addopts= --timeout 300 {extra} {' '.join('tests/' + f for f in files)} > {log} 2>&1", env = env)
    s = log.read_text(errors = "replace"); m = re.findall(r"^(?:=+ )?(.*(?:passed|failed|error).* in .*?)(?: =+)?$", s, re.M); R["sum"].append(f"{name}: {m[-1] if m else 'NO SUMMARY ' + s[-600:]}")
    fails.extend(sorted({re.sub(r" - .*", "", l) for l in s.splitlines() if re.match(r"(FAILED|ERROR) ", l)})); print("SUM", a.state, R["sum"][-1], flush = True)
if not bad:
    sh("nproc; free -g | head -2; uptime"); run("settle_gc", ["test_diffusion_settle_gc.py"], ""); run("files", [f for f in have if f != "test_diffusion_settle_gc.py"], "--dist loadfile -n 8")
R["failed"] = fails; R["done"] = not bad and not any("NO SUMMARY" in x for x in R["sum"]); print("FAILED LIST", a.state, len(fails), *fails[:150], sep = "\n", flush = True)
OUT.write_text(json.dumps(R, indent = 1), encoding = "utf-8")

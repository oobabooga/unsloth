#!/usr/bin/env python3
"""Parent (AM17): prepares the parent state one factor at a time, then launches am17_child.py.
argv: checkout spec_json. spec = {torch, launch, env, child_argv, parent_out}
  torch : none | import | init (torch.cuda.is_available) | alloc (holds a CUDA tensor) | detect (Studio
          detect_hardware) | studio_main (import Studio's main module, then detect_hardware)
  launch: mp (spawn context Process) | popen (plain subprocess) | mp_studio (Studio's training spawn:
          its _CTX, child_environment_for_spawn, native_path_secret_removed_for_child_start,
          run_without_native_path_secret, daemon=True)
  env   : inherit | pre_torch (os.environ restored to the snapshot taken before the parent state, for the launch)
Observes only; writes JSON to spec.parent_out."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ck, spec = sys.argv[1], json.loads(sys.argv[2])
    backend = os.path.join(ck, "studio", "backend")
    sys.path.insert(0, HERE)
    res = {"spec": {k: v for k, v in spec.items() if k != "child_argv"}}
    env0 = dict(os.environ)
    mode = spec["torch"]
    t = time.time()
    if mode in ("detect", "studio_main") or spec["launch"] == "mp_studio":
        sys.path.insert(0, backend)
    if mode == "studio_main":
        try:
            import main as _studio_main  # noqa: F401  (Studio's module-level env setup)
            res["studio_main"] = "imported"
        except BaseException as e:
            res["studio_main"] = "error " + repr(e)[:300]
    if mode in ("detect", "studio_main"):
        from utils.hardware import detect_hardware
        res["detect"] = str(detect_hardware())
    elif mode in ("import", "init", "alloc"):
        import torch
        if mode in ("init", "alloc"):
            res["cuda"] = torch.cuda.is_available()
        if mode == "alloc":
            HOLD = torch.ones(64 << 20, device = "cuda")  # 256 MiB held for the child's lifetime
            torch.cuda.synchronize()
            res["held_mib"] = HOLD.numel() * 4 >> 20
    res["parent_prep_s"] = round(time.time() - t, 2)
    res["torch_loaded"] = "torch" in sys.modules
    if "torch" in sys.modules:
        import torch
        res["torch"] = torch.__version__
        try:
            res["parent_mem_get_info_gib"] = [round(x / 2**30, 2) for x in torch.cuda.mem_get_info()] if torch.cuda.is_initialized() else "uninit"
        except Exception as e:
            res["parent_mem_err"] = repr(e)[:100]
    env1 = dict(os.environ)
    res["env_added"] = {k: env1[k] for k in env1 if k not in env0}
    res["env_changed"] = {k: [env0[k], env1[k]] for k in env1 if k in env0 and env0[k] != env1[k]}
    res["env_removed"] = [k for k in env0 if k not in env1]
    if spec["env"] == "pre_torch":
        os.environ.clear(); os.environ.update(env0)
    argv = spec["child_argv"]
    child = os.path.join(HERE, "am17_child.py")
    if spec["launch"] == "popen":
        p = subprocess.run([sys.executable, "-u", child] + argv, env = dict(os.environ))
        res["child_exitcode"] = p.returncode
    elif spec["launch"] == "mp":
        import multiprocessing as mp
        import am17_child
        p = mp.get_context("spawn").Process(target = am17_child.run, args = (argv,))
        p.start(); p.join()
        res["child_exitcode"] = p.exitcode
    elif spec["launch"] == "mp_studio":
        import am17_child
        from core.training.training import _CTX
        from utils.hf_cache_settings import child_environment_for_spawn, get_hf_cache_paths
        from utils.native_path_leases import native_path_secret_removed_for_child_start, run_without_native_path_secret
        cache_env = get_hf_cache_paths().child_env({})
        try:
            from utils.rocm_pal_env import training_worker_copy_serialize_env  # head only
            cache_env.update(training_worker_copy_serialize_env())
            res["helper"] = True
        except ImportError:
            res["helper"] = False
        res["worker_env_override"] = {k: v for k, v in cache_env.items() if k.startswith(("AMD_", "PAL_"))}
        res["cache_env_keys"] = sorted(cache_env)
        with child_environment_for_spawn(cache_env), native_path_secret_removed_for_child_start():
            q1, q2 = _CTX.Queue(), _CTX.Queue()
            p = _CTX.Process(target = run_without_native_path_secret, args = (am17_child.run, argv), daemon = True)
            p.start()
        p.join()
        res["child_exitcode"] = p.exitcode
        res["parent_env_after"] = {k: os.environ.get(k) for k in ("AMD_SERIALIZE_COPY", "PAL_DISABLE_SDMA", "UNSLOTH_AMD_SERIALIZE_COPY_DEFAULTED")}
    res["parent_total_s"] = round(time.time() - t, 1)
    with open(spec["parent_out"], "w", encoding = "utf-8") as f:
        json.dump(res, f, indent = 1, default = str)


if __name__ == "__main__":
    main()

import argparse
import importlib.util
import json
import os
import socket
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
args = p.parse_args()
site = args.checkout / "studio/backend/core/inference/sandbox_site/sitecustomize.py"
with socket.socket() as checkpoint, socket.socket() as other:
    for service in (checkpoint, other):
        service.bind(("127.0.0.1", 0))
        service.listen(1)
    os.environ["_UNSLOTH_EGRESS_ONLY"] = "127.0.0.1:%d" % checkpoint.getsockname()[1]
    spec = importlib.util.spec_from_file_location("studio_site", site)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = {"platform": sys.platform, "state": args.state}
    for name, service in (("checkpoint", checkpoint), ("other", other)):
        try:
            with socket.create_connection(service.getsockname(), timeout=3):
                result[name] = "connected"
        except PermissionError:
            result[name] = "refused"
args.out.write_text(json.dumps(result), encoding="utf-8")

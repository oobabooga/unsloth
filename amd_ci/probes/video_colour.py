import argparse, inspect, io, json, sys, tempfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--checkout", type=Path)
p.add_argument("--state")
p.add_argument("--out", type=Path)
a = p.parse_args()
sys.path.insert(0, str(a.checkout / "studio" / "backend"))
import torch, av
from core.inference.video_frames import device_uint8
from core.inference.video_minimax_h3 import transcode_video_to_mp4

frames = torch.tensor([60, 200, 30], device="cuda", dtype=torch.float16) / 255
host = device_uint8(frames.view(1,3,1,1).expand(8,3,96,96).contiguous())
data = dict(hip=torch.version.hip, gpu=torch.cuda.get_device_name(), device=frames.device.type,
            input=host[0,32,32].tolist())
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "frames.avi"
    with av.open(str(path), "w", format="avi") as dst:
        stream = dst.add_stream("rawvideo", rate=8)
        stream.width, stream.height, stream.pix_fmt = 96, 96, "bgr24"
        for frame in host:
            dst.mux(stream.encode(av.VideoFrame.from_ndarray(frame.numpy(), format="bgr24")))
        dst.mux(stream.encode())
    def read(**kw):
        with av.open(io.BytesIO(transcode_video_to_mp4(path, fps=8, **kw))) as clip:
            decoded = list(clip.decode(video=0))
            rgb = decoded[0].reformat(format="rgb24",src_colorspace="ITU709",dst_colorspace="DEFAULT")
            return [int(clip.streams.video[0].codec_context.colorspace), len(decoded), rgb.to_ndarray()[32,32].tolist()]
    data["control"] = read(h3=True)
    data["standard"] = read()
    data["native"] = read(**({"bt709": True} if "bt709" in inspect.signature(transcode_video_to_mp4).parameters else {}))
a.out.write_text(json.dumps(data), encoding="utf-8")

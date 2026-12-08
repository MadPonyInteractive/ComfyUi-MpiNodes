"""CPU checks for img.py MpiImageFromBatchView, MpiSaveVideoChunked and MpiSaveExrChunked against the
core chain they replace in Cubric Studio's SDR to HDR graph (cut -> crop -> colour -> Create Video ->
Save Video, and colour -> Save Image (Advanced) EXR). No GPU. Needs a ComfyUI checkout (arg 1):

    <engine>/python_embeded/python.exe tests/test_hdr_save_chunked.py [ComfyUI dir]
"""
import gc
import os
import sys
import tempfile
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
comfy_dir = sys.argv[1] if len(sys.argv) > 1 else "G:/ComfyUi/ComfyUI"
sys.path.insert(0, comfy_dir)
os.chdir(comfy_dir)

import importlib  # noqa: E402
import types  # noqa: E402

import av  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

import folder_paths  # noqa: E402
import server  # noqa: E402

server.PromptServer.instance = types.SimpleNamespace(asset_manager=types.SimpleNamespace(enabled=False))
from comfy_extras import nodes_images as NI, nodes_video as NV  # noqa: E402

pack = types.ModuleType("mpipack")
pack.__path__ = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.modules["mpipack"] = pack
img = importlib.import_module("mpipack.img")

out_dir = tempfile.mkdtemp(prefix="mpi_hdr_save_")
folder_paths.set_output_directory(out_dir)
hid = types.SimpleNamespace(prompt=None, extra_pnginfo=None)
NV.SaveVideo.hidden = hid
NI.SaveImageAdvanced.hidden = hid


def first(r):
    return r.args[0] if hasattr(r, "args") else r[0]


def core_chain(decoded, frames, w, h, x, y, fps, tag):
    cut = first(NI.ImageFromBatch.execute(decoded, 0, frames))
    crop = first(NI.ImageCrop.execute(cut, w, h, x, y))
    hlg = first(NI.ImageColorSpace.execute(crop, "HDR ACEScct", "HDR"))
    NV.SaveVideo.execute(first(NV.CreateVideo.execute(hlg, fps, None, "auto", "HDR", "none", "auto")),
                         f"{tag}/hlg", {"format": "auto", "codec": {"codec": "auto"}})
    cg = first(NI.ImageColorSpace.execute(crop, "HDR ACEScct", "linear ACEScg"))
    NI.SaveImageAdvanced.execute(cg, f"{tag}/exr/frame", {"format": "exr", "bit_depth": "16-bit float", "input_color_space": "linear ACEScg"})
    NV.SaveVideo.execute(first(NV.CreateVideo.execute(crop, fps, None, 10, "sRGB", "none", "444")),
                         f"{tag}/log", {"format": "mov", "codec": {"codec": "prores"}})


def chunked_chain(decoded, frames, w, h, x, y, fps, tag, chunk):
    cut = img.MpiImageFromBatchView().doit(decoded, 0, frames)[0]
    crop = first(NI.ImageCrop.execute(cut, w, h, x, y))
    ui = [img.MpiSaveVideoChunked().doit(crop, fps, f"{tag}/hlg", "HDR ACEScct", "HDR", "auto", "auto", "auto", "auto", chunk)["ui"],
          img.MpiSaveExrChunked().doit(crop, f"{tag}/exr/frame", "HDR ACEScct", "linear ACEScg", "16-bit float", chunk)["ui"],
          img.MpiSaveVideoChunked().doit(crop, fps, f"{tag}/log", "none", "sRGB", "10", "444", "mov", "prores", chunk)["ui"]]
    return ui


def frames_of(path):
    with av.open(path) as c:
        s = c.streams.video[0]
        meta = (s.codec_context.name, s.codec_context.pix_fmt, s.codec_context.color_primaries, s.codec_context.color_trc, s.frames)
        return meta, [np.concatenate([np.asarray(p).ravel() for p in f.planes]) for f in c.decode(video=0)]


def files(tag):
    root = os.path.join(out_dir, tag)
    return sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs)


# 1. Same files as the core chain. Odd sizes: a short last chunk, a crop off the edges, frozen frames cut.
torch.manual_seed(0)
decoded = torch.rand(21, 72, 104, 3) * 0.9 + 0.02   # ACEScct codes, the decoder's range
args = (17, 96, 64, 3, 5, 24.0)
core_chain(decoded, *args, "core")
ui = chunked_chain(decoded, *args, "chunk", 4)
assert files("core") == files("chunk"), (files("core"), files("chunk"))
assert len([f for f in files("chunk") if f.endswith(".exr")]) == 17
for f in files("core"):
    a = open(os.path.join(out_dir, "core", f), "rb").read()
    b = open(os.path.join(out_dir, "chunk", f), "rb").read()
    if f.endswith(".exr"):
        assert a == b, f"{f}: EXR bytes differ"
    else:
        ma, fa = frames_of(os.path.join(out_dir, "core", f))
        mb, fb = frames_of(os.path.join(out_dir, "chunk", f))
        assert ma == mb, (f, ma, mb)
        assert len(fa) == len(fb) == 17, (f, len(fa), len(fb))
        assert all(np.array_equal(p, q) for p, q in zip(fa, fb)), f"{f}: decoded frames differ"
        print(f"{f}: {ma} same decoded frames; file bytes {'same' if a == b else 'differ (container only)'}")
assert ui[0]["images"][0]["filename"].endswith(".mp4") and ui[0]["animated"] == (True,)
assert len(ui[1]["images"]) == 17 and ui[2]["images"][0]["filename"].endswith(".mov")
print("same files as core: ok")

# The view is a view (no copy), and it cuts like core.
v = img.MpiImageFromBatchView().doit(decoded, 0, 17)[0]
assert v.data_ptr() == decoded.data_ptr() and torch.equal(v, first(NI.ImageFromBatch.execute(decoded, 0, 17)))

# The input side: scale -> mirror pad -> colour in one chunked node = core's three nodes.
src = torch.rand(11, 30, 52, 3)
for method in ("lanczos", "bilinear"):
    a = first(NI.PadImageNode.execute(__import__("nodes").ImageScale().upscale(src, method, 90, 52, "disabled")[0],
                                      {"padding_type": "pad to multiple", "multiple": 32}, {"padding_style": "mirror image"}))
    a = first(NI.ImageColorSpace.execute(a, "sRGB", "HDR ACEScct"))
    b = img.MpiImageScalePadColorChunked().doit(src, method, 90, 52, "disabled", 32, "sRGB", "HDR ACEScct", 4)[0]
    # Scale and pad are bit-identical per chunk. Core's colour maths moves the last float32 bit of a few
    # pixels with the tensor's size (vector loop vs scalar tail): core alone does that when only the CPU
    # thread count changes. So: 1 ulp at most, never more.
    assert a.shape == b.shape == (11, 64, 96, 3), (method, a.shape, b.shape)
    assert torch.allclose(a, b, rtol=2.5e-7, atol=0), (method, (a - b).abs().max().item())
print("scale + pad + colour, same pixels as core (within core's own last-bit noise): ok")

# 2. RAM above the decoded clip, in clip copies: core chain vs chunked chain.
proc = psutil.Process()
peak = [0]
stop = [False]


def sample():
    while not stop[0]:
        peak[0] = max(peak[0], proc.memory_info().rss)
        time.sleep(0.002)


threading.Thread(target=sample, daemon=True).start()
frames = 24
big = torch.rand(frames + 1, 736, 1296, 3) * 0.9 + 0.02
copy = frames * 736 * 1280 * 3 * 4
res = {}
for name, fn in (("chunked", lambda: chunked_chain(big, frames, 1280, 720, 8, 8, 24.0, "ram_chunk", 2)),
                 ("core", lambda: core_chain(big, frames, 1280, 720, 8, 8, 24.0, "ram_core"))):
    gc.collect()
    time.sleep(0.2)
    base = proc.memory_info().rss
    peak[0] = base
    fn()
    res[name] = (peak[0] - base) / copy
    gc.collect()
stop[0] = True
print(f"extra RAM while saving, in clip copies: chunked {res['chunked']:.2f}, core {res['core']:.2f}")
assert res["chunked"] < 7 * 2 / frames, res  # ~6 working copies of ONE 2-frame chunk, no whole clip
assert res["core"] > 2.0, res
print("ok")

"""CPU checks for img.py MpiImageColorSpaceChunked against core ImageColorSpace. No GPU.
Needs a ComfyUI checkout for comfy_extras (arg 1, default the bench):

    G:/ComfyUi/python_embeded/python.exe tests/test_color_space_chunked.py [ComfyUI dir]
"""
import gc
import os
import sys
import threading
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
comfy_dir = sys.argv[1] if len(sys.argv) > 1 else "G:/ComfyUi/ComfyUI"
sys.path.insert(0, comfy_dir)

import importlib  # noqa: E402
import types  # noqa: E402

import psutil  # noqa: E402
import torch  # noqa: E402
from comfy_extras.nodes_images import ImageColorSpace  # noqa: E402

# img.py imports its siblings relatively, and the pack root has a json.py that shadows the
# stdlib: load img as a submodule of a bare package, without the pack's __init__.
pack = types.ModuleType("mpipack")
pack.__path__ = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.modules["mpipack"] = pack
MpiImageColorSpaceChunked = importlib.import_module("mpipack.img").MpiImageColorSpaceChunked


def core(image, src, dst):
    return ImageColorSpace.execute(image, src, dst).args[0]


node = MpiImageColorSpaceChunked()
torch.manual_seed(0)
clip = torch.rand(21, 40, 56, 3) * 1.2 - 0.05  # odd length: last chunk is short; a few out-of-range values

# The three conversions the SDR to HDR Flow makes, plus the whole-batch ones.
for src, dst in (("sRGB", "HDR ACEScct"), ("HDR ACEScct", "HDR"), ("HDR ACEScct", "linear ACEScg"),
                 ("HDR", "sRGB"), ("HDR PQ", "HDR"), ("linear", "linear"), ("HDR LogC3", "HDR PQ")):
    a = core(clip, src, dst)
    b = node.doit(clip, src, dst, 4)[0]
    assert a.shape == b.shape and a.dtype == b.dtype, (src, dst, a.shape, b.shape)
    assert torch.equal(a, b), f"{src} -> {dst}: max diff {(a - b).abs().max().item()}"
print("same pixels as core: ok")

# RAM: a 2K-size clip, chunk 4. Core needs 4-7 extra copies; the chunked node its output + ~6 chunks.
proc = psutil.Process()
frames = 24
big = torch.rand(frames, 1472, 2592, 3)
copy = big.numel() * 4
peak = [0]
stop = [False]


def sample():
    while not stop[0]:
        peak[0] = max(peak[0], proc.memory_info().rss)
        time.sleep(0.002)


threading.Thread(target=sample, daemon=True).start()
results = {}
for name, fn in (("chunked", lambda: node.doit(big, "sRGB", "HDR ACEScct", 4)[0]),
                 ("core", lambda: core(big, "sRGB", "HDR ACEScct"))):
    gc.collect()
    time.sleep(0.2)
    base = proc.memory_info().rss
    peak[0] = base
    out = fn()
    results[name] = (peak[0] - base) / copy
    del out
    gc.collect()
stop[0] = True
print(f"extra RAM while converting, in clip copies: chunked {results['chunked']:.2f}, core {results['core']:.2f}")
assert results["chunked"] < 1.0 + 7 * 4 / frames, results  # the output + ~6 copies of ONE chunk
assert results["core"] > 3.0, results
print("ok")

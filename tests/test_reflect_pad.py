"""CPU checks for img.py MpiImageReflectPad (Cubric Studio MPI-1765). No GPU, tiny tensors.
Needs a ComfyUI checkout on the path (arg 1, default the bench):

    G:/ComfyUi/python_embeded/python.exe tests/test_reflect_pad.py [ComfyUI dir]
"""
import importlib
import os
import sys
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
comfy_dir = sys.argv[1] if len(sys.argv) > 1 else "G:/ComfyUi/ComfyUI"
sys.path.insert(0, comfy_dir)

import torch  # noqa: E402

# img.py imports its siblings relatively, and the pack root has a json.py that shadows the
# stdlib: load img as a submodule of a bare package, without the pack's __init__.
pack = types.ModuleType("mpipack")
pack.__path__ = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.modules["mpipack"] = pack
img = importlib.import_module("mpipack.img")
node = img.MpiImageReflectPad()
idx = img.reflect_pad_indices


def clip(n):
    """n frames, frame i filled with the value i, so a frame's value is its source index."""
    return torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1).expand(n, 2, 3, 3).contiguous()


def order(images):
    return [int(v) for v in images[:, 0, 0, 0].tolist()]


# Video Edit's last window: 93 frames padded to the H3 grid (107): the 14 frames before the last, backwards.
assert idx(93, 107) == list(range(91, 77, -1)), idx(93, 107)
out = node.doit(clip(93), 107)[0]
assert out.shape == (107, 2, 3, 3), out.shape
assert order(out) == list(range(93)) + list(range(91, 77, -1))
# The last frame is never shown twice in a row.
assert order(out)[92] != order(out)[93]

# A clip already on the grid, or longer, comes out as it is (the same tensor, no copy).
c = clip(107)
assert node.doit(c, 107)[0] is c
assert node.doit(c, 50)[0] is c

# Shorter than the pad: bounces at the start and goes forward again, never holding a frame.
assert idx(4, 12) == [2, 1, 0, 1, 2, 3, 2, 1], idx(4, 12)
assert order(node.doit(clip(4), 12)[0]) == [0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1]
assert idx(2, 6) == [0, 1, 0, 1]

# One frame has nothing to play backwards: it repeats.
assert order(node.doit(clip(1), 5)[0]) == [0, 0, 0, 0, 0]

print("test_reflect_pad: all checks passed")

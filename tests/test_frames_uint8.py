"""CPU checks for video._frames_uint8 (MPI-1829): the chunked IMAGE -> uint8 conversion MpiSaveVideo uses.

    G:/ComfyUi/python_embeded/python.exe tests/test_frames_uint8.py
"""
import importlib
import os
import sys
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
video = importlib.import_module("mpinodes.video")


def test_same_bytes_as_the_whole_batch():
    g = torch.Generator().manual_seed(0)
    for n in (1, 7, 8, 9, 21):  # under, at and over a chunk
        img = torch.rand(n, 5, 6, 4, generator=g) * 1.4 - 0.2  # out of range on both sides, and an alpha channel
        old = img[..., :3].clamp(0.0, 1.0).mul(255.0).round().to("cpu", torch.uint8).contiguous()
        new = video._frames_uint8(img, torch)
        assert new.dtype == torch.uint8 and new.is_contiguous() and torch.equal(old, new), n


def test_input_not_mutated():
    img = torch.rand(10, 4, 4, 3) * 2
    keep = img.clone()
    video._frames_uint8(img, torch)
    assert torch.equal(img, keep)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL PASS")

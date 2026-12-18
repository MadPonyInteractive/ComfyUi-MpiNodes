"""CPU checks for MpiDecodeSaveVideo's output resize (Cubric Studio MPI-2010).

`width` + `height` above 0: every streamed part is scaled with Lanczos before it is written, so the file is the one
MpiSaveVideo writes for the whole decode scaled the same way. 0 (or the decoded size) leaves the file untouched.
Reuses test_decode_stream's random-weight H3 decoder and fake VAE (same requirements: a ComfyUI checkout, PyAV).

    G:/ComfyUi/python_embeded/python.exe tests/test_decode_resize.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import test_decode_stream as t  # noqa: E402  (sets up ComfyUI, the output folder and the stubs)

ds = t.ds


def _whole_u8(z):
    whole = t.MODEL.decode(z.clone())
    images = whole[0].permute(1, 2, 3, 0).contiguous()
    return images.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()


@torch.no_grad()
def test_resize_part_u8_lands_on_the_size():
    data = (np.random.default_rng(0).random((3, 40, 64, 3)) * 255).astype(np.uint8)
    out = ds.resize_part_u8(data, 96, 60)
    assert out.shape == (3, 60, 96, 3) and out.dtype == np.uint8


@torch.no_grad()
def test_node_resize_matches_save_video_of_the_scaled_decode():
    z = t.latent(12, seed=7, hw=(8, 8))  # 128 x 128, ~45 frames: more than one streamed part
    scaled = ds.resize_part_u8(_whole_u8(z), 96, 64)
    ref = t.read_frames(t.save_ref(torch.from_numpy(scaled).float().div(255.0), 24.0, "rs_ref"))
    got = t.read_frames(ds.MpiDecodeSaveVideo().doit({"samples": z}, t.FakeVAE(t.MODEL), 24.0, "rs_got",
                                                     width=96, height=64)["result"][0])
    assert got.shape == ref.shape == (ref.shape[0], 64, 96, 3) and np.array_equal(got, ref), (got.shape, ref.shape)
    # and the cut still counts frames of the scaled clip
    cut = t.read_frames(ds.MpiDecodeSaveVideo().doit({"samples": z}, t.FakeVAE(t.MODEL), 24.0, "rs_cut",
                                                     num_frames=20, width=96, height=64)["result"][0])
    assert cut.shape == (20, 64, 96, 3)


@torch.no_grad()
def test_zero_or_same_size_leaves_the_file_as_it_was():
    z = t.latent(6, seed=3, hw=(8, 8))
    plain = t.read_frames(ds.MpiDecodeSaveVideo().doit({"samples": z}, t.FakeVAE(t.MODEL), 24.0, "rs_plain")["result"][0])
    h, w = plain.shape[1:3]
    for kw in ({"width": 0, "height": 0}, {"width": 96, "height": 0}, {"width": w, "height": h}):
        got = t.read_frames(ds.MpiDecodeSaveVideo().doit({"samples": z}, t.FakeVAE(t.MODEL), 24.0, "rs_keep", **kw)["result"][0])
        assert np.array_equal(got, plain), kw


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

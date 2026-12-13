"""CPU checks for scene3d/moge/model_v2.py (MpiNormalImage / MpiNormalVideo, Cubric Studio MPI-1793).
No ComfyUI, no GPU, no weights. Run with the engine's python:

    G:/ComfyUi/python_embeded/python.exe tests/test_normals.py

Parity with upstream MoGe-2 on the real checkpoint was measured once (0.006 deg mean, fp32) and
lives in the card's findings; these checks keep the colour coding and the slim loader honest.
"""
import importlib
import os
import sys
import types

import torch

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_pkg = types.ModuleType("mpinodes_t")
_pkg.__path__ = [_root]
sys.modules["mpinodes_t"] = _pkg
m = importlib.import_module("mpinodes_t.scene3d.moge.model_v2")

# The shipped moge-2-vitl-normal config, heads cut down so the check is quick on a CPU.
CONFIG = {
    "encoder": {"backbone": "dinov2_vitl14", "intermediate_layers": [5, 11, 17, 23], "dim_out": 64},
    "neck": {"dim_in": [66, 2, 2, 2, 2], "dim_out": None, "dim_res_blocks": [64, 32, 32, 32, 32],
             "num_res_blocks": [0, 1, 1, 1, 0], "res_block_in_norm": "none", "res_block_hidden_norm": "none",
             "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]},
    "normal_head": {"dim_in": [64, 32, 32, 32, 32], "dim_out": [None, None, None, None, 3],
                    "dim_res_blocks": [64, 32, 32, 32, 32], "num_res_blocks": [0, 1, 1, 1, 0],
                    "res_block_in_norm": "none", "res_block_hidden_norm": "none",
                    "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]},
    "mask_head": {"dim_in": [64, 32, 32, 32, 32], "dim_out": [None, None, None, None, 1],
                  "dim_res_blocks": [64, 32, 32, 32, 32], "num_res_blocks": [0, 1, 1, 1, 0],
                  "res_block_in_norm": "none", "res_block_hidden_norm": "none",
                  "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"]},
    "num_tokens_range": [1200, 3600],
}


def test_colours():
    facing = torch.tensor([[[[0.0, 0.0, -1.0]]]])  # towards the camera (OpenCV z forward)
    up = torch.tensor([[[[0.0, -1.0, 0.0]]]])  # OpenCV y is down
    right = torch.tensor([[[[1.0, 0.0, 0.0]]]])
    gl, dx = m.CONVENTIONS
    assert torch.allclose(m.normal_rgb(facing, gl).flatten(), torch.tensor([0.5, 0.5, 1.0]))
    assert torch.allclose(m.normal_rgb(up, gl).flatten(), torch.tensor([0.5, 1.0, 0.5]))  # OpenGL: up = green
    assert torch.allclose(m.normal_rgb(up, dx).flatten(), torch.tensor([0.5, 0.0, 0.5]))  # DirectX: down = green
    assert torch.allclose(m.normal_rgb(right, gl).flatten(), torch.tensor([1.0, 0.5, 0.5]))
    assert m.normal_rgb(torch.zeros(2, 3, 5, 3)).shape == (2, 3, 3, 5)


def test_slim_load_and_forward():
    torch.manual_seed(0)
    full = m.MoGe2Normal(**CONFIG)
    sd = dict(full.state_dict())
    sd["points_head.output_blocks.4.weight"] = torch.zeros(1)  # a dropped head's key is ignored
    model = m.MoGe2Normal.from_state_dict(sd, {**CONFIG, "points_head": {}, "scale_head": {}})
    assert not model.training
    n, _ = model.infer(torch.rand(1, 3, 56, 84), resolution_level=0, use_fp16=False)
    assert n.shape == (1, 56, 84, 3)
    assert torch.allclose(n.norm(dim=-1), torch.ones(1, 56, 84), atol=1e-4)
    assert model.num_tokens(0) == 1200 and model.num_tokens(9) == 3600


def test_sky_painted_facing_the_camera():
    normal = torch.nn.functional.normalize(torch.rand(1, 2, 2, 3) - 0.5, dim=-1)
    surface = torch.tensor([[[True, False], [False, True]]])
    out = m.paint_unmasked(normal, surface)
    assert torch.equal(out[surface], normal[surface])
    for conv in m.CONVENTIONS:  # the sky is one flat colour in both codes
        rgb = m.normal_rgb(out, conv).permute(0, 2, 3, 1)[~surface]
        assert torch.allclose(rgb, torch.tensor([0.5, 0.5, 1.0]).expand_as(rgb))


def test_mask_head_paints_no_surface():
    torch.manual_seed(0)
    model = m.MoGe2Normal.from_state_dict(dict(m.MoGe2Normal(**CONFIG).state_dict()), CONFIG)
    assert model.mask_head is not None
    torch.nn.init.zeros_(model.mask_head.output_blocks[4].weight)
    torch.nn.init.constant_(model.mask_head.output_blocks[4].bias, -5.0)  # "no surface" everywhere
    n, surface = model.infer(torch.rand(1, 3, 56, 84), resolution_level=0, use_fp16=False)
    assert (surface < 0.5).all()
    assert torch.equal(n, torch.tensor(m.FACING).expand(1, 56, 84, 3))


def test_old_file_without_mask_head_loads():
    torch.manual_seed(0)
    old = {k: v for k, v in CONFIG.items() if k != "mask_head"}
    sd = {k: v for k, v in m.MoGe2Normal(**CONFIG).state_dict().items() if not k.startswith("mask_head.")}
    model = m.MoGe2Normal.from_state_dict(sd, old)
    assert model.mask_head is None
    n, surface = model.infer(torch.rand(1, 3, 56, 84), resolution_level=0, use_fp16=False)
    assert n.shape == (1, 56, 84, 3) and surface is None


def test_video_blends_the_sky_mask_over_frames():
    torch.manual_seed(0)
    model = m.MoGe2Normal.from_state_dict(dict(m.MoGe2Normal(**CONFIG).state_dict()), CONFIG)
    torch.nn.init.zeros_(model.mask_head.output_blocks[4].weight)
    torch.nn.init.constant_(model.mask_head.output_blocks[4].bias, -5.0)  # this frame alone: all sky
    img = torch.rand(1, 3, 56, 84)
    alone, s = model.infer(img, resolution_level=0, use_fp16=False)
    assert (alone == torch.tensor(m.FACING)).all()
    held, s2 = model.infer(img, resolution_level=0, use_fp16=False, prev_surface=torch.ones(1, 56, 84), follow=0.25)
    assert torch.allclose(s2, 0.25 * s + 0.75)  # the last frame said surface: one frame of sky does not flip it
    assert not (held == torch.tensor(m.FACING)).all(-1).any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

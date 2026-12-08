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
    n = model.infer(torch.rand(1, 3, 56, 84), resolution_level=0, use_fp16=False)
    assert n.shape == (1, 56, 84, 3)
    assert torch.allclose(n.norm(dim=-1), torch.ones(1, 56, 84), atol=1e-4)
    assert model.num_tokens(0) == 1200 and model.num_tokens(9) == 3600


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

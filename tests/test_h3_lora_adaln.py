"""CPU checks for help_funcs.fit_lora_adaln: a pruned H3 LoRA's adaln part on H3-Tiny's 16-column curve basis.
No GPU. The last check reads the real weights and is skipped where they are missing. Run with the engine's python:

    G:/ComfyUi/python_embeded/python.exe tests/test_h3_lora_adaln.py

help_funcs imports comfy/folder_paths: set COMFYUI_DIR, default G:/ComfyUi/ComfyUI.
Cubric Studio MPI-2035: on H3 Reference Low the Turbo Fusion LoRA logged "shape '[96768, 16]' is invalid" for 43 modules
every step, and core still added the bias half of each.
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
hf = importlib.import_module("mpinodes.help_funcs")
import comfy.utils  # type: ignore  # noqa: E402

A = "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight"
CURVE = comfy.utils.load_torch_file(hf._H3_CURVE_FILE, safe_load=True)["adaln_t_table"]
SIGNS = torch.tensor([1., 1., -1., 1., -1., 1., 1., -1.])
WIDE = torch.cat([CURVE * SIGNS, torch.randn(1025, 8, generator=torch.Generator().manual_seed(0)) * 1e-8], 1)


class MiniMaxH3Model:
    def __init__(self, table):
        self.blocks = [object()] * 42
        if table is not None:
            self.adaln_t_table = table


def patcher(dm):
    return types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))


def make_lora():
    g = torch.Generator().manual_seed(1)
    return {A: torch.randn(32, 8, generator=g), A.replace("lora_A.weight", "diff_b"): torch.randn(4, generator=g),
            "diffusion_model.blocks.0.mlp.fc2.lora_A.weight": torch.randn(32, 5376, generator=g)}


def test_same_effect_on_the_wide_basis():
    lora = make_lora()
    out = hf.fit_lora_to_model(lora, patcher(MiniMaxH3Model(WIDE)))
    assert out[A].shape == (32, 16) and out[A].dtype == lora[A].dtype
    want, got = CURVE @ lora[A].T, WIDE @ out[A].T
    assert (got - want).norm() < 1e-4 * want.norm()
    # the trap: padding with zeros fits the shape and is wrong
    padded = WIDE @ torch.cat([lora[A], torch.zeros(32, 8)], 1).T
    assert (padded - want).norm() > 1e-2 * want.norm()


def test_everything_else_is_untouched():
    lora = make_lora()
    out = hf.fit_lora_to_model(lora, patcher(MiniMaxH3Model(WIDE)))
    assert out.keys() == lora.keys() and lora[A].shape == (32, 8)
    assert all(out[k] is lora[k] for k in lora if k != A)


def test_left_alone_when_it_already_fits_or_is_another_curve():
    lora = make_lora()
    assert hf.fit_lora_adaln(lora, CURVE) is lora
    other = torch.randn(1025, 16, generator=torch.Generator().manual_seed(2))
    assert hf.fit_lora_adaln(lora, other) is lora
    assert hf.fit_lora_to_model(lora, patcher(MiniMaxH3Model(None)))[A] is lora[A]


def test_one_lora_on_two_tiny_models():
    lora = make_lora()
    assert hf.fit_lora_to_model(lora, patcher(MiniMaxH3Model(WIDE)))[A].shape[1] == 16
    assert hf.fit_lora_to_model(lora, patcher(MiniMaxH3Model(CURVE)))[A].shape[1] == 8


def test_real_files():
    from safetensors import safe_open
    tiny = "M:/CubricModels/diffusion_models/minimax_h3_tiny_17b_ref2va_int8_convrot.safetensors"
    fusion = "M:/CubricModels/loras/minimax-h3/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors"
    if not (os.path.exists(tiny) and os.path.exists(fusion)):
        print("  skip: weights not on this box")
        return
    with safe_open(tiny, "pt") as f:
        table = f.get_tensor("adaln_t_table")
        shapes = {k: f.get_slice(k).get_shape() for k in f.keys() if k.endswith("adaln_proj.linear.weight")}
    lora = comfy.utils.load_torch_file(fusion, safe_load=True)
    out = hf.fit_lora_to_model(lora, patcher(MiniMaxH3Model(table)))
    assert len(shapes) == 43
    kept = hf.remap_lora_h3_tiny(lora)
    for name, shape in shapes.items():
        k = f"diffusion_model.{name.removesuffix('.weight')}"
        a, b = out[f"{k}.lora_A.weight"], out[f"{k}.lora_B.weight"]
        assert [b.shape[0], a.shape[1]] == list(shape), (name, a.shape, b.shape, shape)
        want = CURVE @ kept[f"{k}.lora_A.weight"].T
        assert (table @ a.T - want).norm() < 1e-4 * want.norm(), name


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

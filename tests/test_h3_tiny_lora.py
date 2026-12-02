"""CPU checks for help_funcs.fit_lora_to_model: a full-H3 LoRA on H3-Tiny 17B is renumbered to Tiny's blocks.
No GPU, no weights. Run with the engine's python:

    G:/ComfyUi/python_embeded/python.exe tests/test_h3_tiny_lora.py

help_funcs imports comfy/folder_paths: set COMFYUI_DIR, default G:/ComfyUi/ComfyUI.
H3-Tiny cut blocks 6-11, 13, 15 of 50 and renumbered the rest 0-41 (Cubric Studio MPI-1723): unmapped, the turbo
LoRA logged 64 "lora key not loaded" lines and landed on the wrong blocks.
"""
import importlib
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))

pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
hf = importlib.import_module("mpinodes.help_funcs")


class MiniMaxH3Model:
    def __init__(self, n):
        self.blocks = [object()] * n


class Sub(MiniMaxH3Model):
    pass


class Other:
    def __init__(self, n):
        self.blocks = [object()] * n


def patcher(dm):
    return types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=dm))


def lora_50():
    d = {}
    for b in range(50):
        for part in ("attn.qkv_proj", "mlp.fc2"):
            d[f"diffusion_model.blocks.{b}.{part}.lora_A.weight"] = f"A{b}{part}"
    d["diffusion_model.final_layer.linear.lora_A.weight"] = "final"
    d["lora_te_text_model_encoder_layers_3_mlp_fc1.lora_down.weight"] = "te"
    return d


def test_tiny_renumbers():
    lora = lora_50()
    out = hf.fit_lora_to_model(lora, patcher(MiniMaxH3Model(42)))
    assert hf.H3_TINY_KEPT[:8] == (0, 1, 2, 3, 4, 5, 12, 14)
    assert len(out) == 42 * 2 + 2, len(out)
    # Tiny block 6 = original block 12; block 41 = original 49; cut blocks gone
    assert out["diffusion_model.blocks.6.attn.qkv_proj.lora_A.weight"] == "A12attn.qkv_proj"
    assert out["diffusion_model.blocks.7.mlp.fc2.lora_A.weight"] == "A14mlp.fc2"
    assert out["diffusion_model.blocks.41.mlp.fc2.lora_A.weight"] == "A49mlp.fc2"
    assert out["diffusion_model.blocks.5.mlp.fc2.lora_A.weight"] == "A5mlp.fc2"
    assert not any(v in (f"A{b}attn.qkv_proj", f"A{b}mlp.fc2") for b in hf.H3_TINY_CUT for v in out.values())
    assert "diffusion_model.blocks.42.mlp.fc2.lora_A.weight" not in out
    assert out["diffusion_model.final_layer.linear.lora_A.weight"] == "final"
    assert out["lora_te_text_model_encoder_layers_3_mlp_fc1.lora_down.weight"] == "te"
    # cached: same dict back for the same LoRA
    assert hf.fit_lora_to_model(lora, patcher(Sub(42))) is out


def test_other_forms():
    lora = {"lora_unet_blocks_12_attn_qkv_proj.lora_down.weight": 1, "transformer.blocks.49.mlp.fc1.lora_B.weight": 2,
            "lora_unet_blocks_9_attn_qkv_proj.lora_down.weight": 3}
    out = hf.remap_lora_h3_tiny(lora)
    assert out == {"lora_unet_blocks_6_attn_qkv_proj.lora_down.weight": 1,
                   "transformer.blocks.41.mlp.fc1.lora_B.weight": 2}, out


def test_left_alone():
    lora = lora_50()
    assert hf.fit_lora_to_model(lora, patcher(MiniMaxH3Model(50))) is lora   # full H3
    assert hf.fit_lora_to_model(lora, patcher(Other(42))) is lora           # another 42-block model
    assert hf.fit_lora_to_model(lora, None) is lora
    assert hf.fit_lora_to_model(None, patcher(MiniMaxH3Model(42))) is None


def test_matches_bench_file():
    """Same keys and tensors as the offline remap the MPI-1723 Low bench ran (if both files are on this box)."""
    src = "M:/CubricModels/loras/minimax-h3/pika_h3_flex_fl2va_comfy_bf16.safetensors"
    ref = "G:/models/loras/minimax-h3-tiny/pika_h3_flex_fl2va_tiny_remap_bf16.safetensors"
    if not (os.path.exists(src) and os.path.exists(ref)):
        print("  skip: bench files not on this box")
        return
    import comfy.utils  # type: ignore
    out = hf.remap_lora_h3_tiny(comfy.utils.load_torch_file(src, safe_load=True))
    want = comfy.utils.load_torch_file(ref, safe_load=True)
    assert out.keys() == want.keys(), (len(out), len(want))
    assert all((out[k] == want[k]).all() for k in want)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

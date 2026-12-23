"""CPU checks for h3_ref_cache on a tiny copy of core's text-encoder stack. No GPU, no weights file.

    <engine>/python_embeded/python.exe tests/test_h3_ref_cache.py

Needs ComfyUI's comfy.text_encoders.llama: set COMFYUI_DIR, default G:/ComfyUi/ComfyUI.
The point is drift: the kept read leans on core's Llama2_.forward and Attention, and this
fails the day core changes them under it.
"""
import dataclasses
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(1, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
import comfy.ops  # noqa: E402
from comfy.text_encoders.llama import Llama2_, Qwen3VL_32BConfig  # noqa: E402

import h3_ref_cache as rc  # noqa: E402


def tiny():
    torch.manual_seed(7)
    cfg = dataclasses.replace(Qwen3VL_32BConfig(), hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                              num_attention_heads=4, num_key_value_heads=2, vocab_size=50)
    cfg.head_dim = 16
    cfg.rope_dims = [4, 6, 6]
    model = Llama2_(cfg, device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return model.eval()


def check_same_as_one_pass():
    llama = tiny()
    with torch.inference_mode():
        embeds = torch.randn(1, 14, 64)
        # explicit 3-row positions, as a sequence with a picture carries them
        pos = torch.arange(14, dtype=torch.float32).repeat(3, 1)
        pos[1, 2:8] = torch.tensor([2, 2, 2, 3, 3, 3.])
        pos[2, 2:8] = torch.tensor([2, 3, 4, 2, 3, 4.])
        whole = llama(None, embeds=embeds, dtype=torch.float32, position_ids=pos)[0]

        kept, kv = rc.read_kept(llama, embeds[:, :9], position_ids=pos[:, :9])
        assert torch.equal(kept, whole[:, :9]), "the kept rows are core's one-pass rows"
        assert len(kv) == 3 and all(k.shape[2] == 9 and n == 9 and k.device.type == "cpu" for k, _, n in kv)

        for cut in (10, 14):    # one new row, then several: only several needs the mask cut
            after = rc.read_after(llama, embeds[:, 9:cut], kv, position_ids=pos[:, 9:cut])
            assert after.shape[1] == cut - 9
            assert torch.allclose(after, whole[:, 9:cut], atol=1e-5), "new rows match the one pass"
        assert all(k.shape[2] == 9 for k, _, _ in kv), "a continue never grows the kept read"

        # no hook is left on the model: a plain pass still runs and still agrees
        assert torch.equal(llama(None, embeds=embeds, dtype=torch.float32, position_ids=pos)[0], whole)
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in llama.modules())


def check_key_and_estimate():
    a = {"type": "image", "data": torch.zeros(1, 64, 96, 3)}
    b = {"type": "image", "data": torch.ones(1, 64, 96, 3)}
    assert rc.items_key([a, b]) == rc.items_key([dict(a), dict(b)])
    assert rc.items_key([a, b]) != rc.items_key([b, a]), "order is part of the identity"
    assert rc.items_key([a]) != rc.items_key([{"type": "image", "data": torch.zeros(1, 96, 64, 3)}])
    assert rc.items_key([a, {"type": "audio"}]) != rc.items_key([a])
    assert rc.estimate_rows([a, {"type": "audio"}]) == 6
    video = {"type": "video", "data": torch.zeros(5, 64, 96, 3)}
    assert rc.estimate_rows([video]) == 18      # 3 two-frame blocks
    img = {"ref_image_1": torch.zeros(1, 8, 8, 3)}
    vid = {"ref_video_1": torch.zeros(20, 8, 8, 3)}
    k = rc.source_key(img, vid, {}, {"ref_audio_1": None}, 1344, 768, 141, "max")
    assert k == rc.source_key(dict(img), dict(vid), {}, {"ref_audio_1": None}, 1344, 768, 141, "max")
    assert k != rc.source_key(img, vid, {}, {"ref_audio_1": None}, 1344, 768, 141, "match"), "the size setting is part of it"
    assert k != rc.source_key({"ref_image_1": torch.ones(1, 8, 8, 3)}, vid, {}, {"ref_audio_1": None}, 1344, 768, 141, "max")
    assert k != rc.source_key(img, vid, {}, {}, 1344, 768, 141, "max")
    assert abs(rc.kv_gb(14088, Qwen3VL_32BConfig()) - 5.37) < 0.01   # measured on the real encoder


class FakeClip:
    """Only what KeptPictureClip itself touches."""
    def __init__(self, hooks=None):
        self.patcher = type("P", (), {"forced_hooks": hooks})()
        self.layer_idx = None
        self.cond_stage_model = object()
        self.calls = []

    def tokenize(self, text, **kw):
        self.calls.append(("tokenize", text, tuple(kw)))
        return {"t": text}

    def encode_from_tokens_scheduled(self, tokens, *a, **kw):
        self.calls.append(("encode", tokens))
        return "core"


def check_falls_back_to_core():
    items = [{"type": "image", "data": torch.zeros(1, 32, 32, 3)}]
    clip = FakeClip()                       # not the H3 encoder
    kept = rc.KeptPictureClip(clip)
    assert kept.encode_from_tokens_scheduled(kept.tokenize("hi", minimax_ref_items=items)) == "core"
    assert clip.calls == [("tokenize", "hi", ("minimax_ref_items",)), ("encode", {"t": "hi"})]
    assert kept.layer_idx is None           # everything else passes through
    assert rc.unsupported(FakeClip(hooks=object())) == "the CLIP carries hooks"


def check_identity_and_drop():
    import comfy.model_management as mm
    clip = FakeClip()
    assert rc.encoder_identity(clip) is None            # no loader record
    here = os.path.abspath(__file__)
    clip.patcher.cached_patcher_init = (None, ([here], None, "MINIMAX", {}))
    again = FakeClip()                                  # the loader ran again: a new object, the same file
    again.patcher.cached_patcher_init = (None, ([here], None, "MINIMAX", {}))
    assert rc.encoder_identity(clip) == rc.encoder_identity(again) is not None
    other = FakeClip()
    other.patcher.cached_patcher_init = (None, ([rc.__file__], None, "MINIMAX", {}))
    assert rc.encoder_identity(other) != rc.encoder_identity(clip)

    # dropped when the engine frees its memory, not when a graph's MpiClearVram unloads the models
    import sys
    import types

    class PromptExecutor:
        def reset(self):
            self.was_reset = True

    sys.modules["execution"] = types.SimpleNamespace(PromptExecutor=PromptExecutor)
    try:
        rc._KEPT.append({"key": "x"})
        rc._drop_with_engine_memory()
        rc._drop_with_engine_memory()                   # wraps once
        mm.unload_all_models()
        assert rc._KEPT, "kept through unload_all_models"
        e = PromptExecutor()
        e.reset()
        assert e.was_reset and not rc._KEPT, "the executor's reset empties the kept reads"
    finally:
        del sys.modules["execution"]


if __name__ == "__main__":
    check_same_as_one_pass()
    check_key_and_estimate()
    check_falls_back_to_core()
    check_identity_and_drop()
    print("ok")

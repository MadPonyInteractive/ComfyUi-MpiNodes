"""CPU checks for h3_prune's model wrapper on a tiny random MiniMax H3 (Cubric Studio MPI-1727). No GPU, no
weights; needs ComfyUI's code (COMFYUI_DIR, default G:/ComfyUi/ComfyUI):

    G:/ComfyUi/python_embeded/python.exe -I tests/test_h3_prune_model.py

- every mask keeping everything: output bit-identical to the stock forward;
- a pruned run: the kept rows keep their rope positions, the reference segments shrink, the target does not;
- a picture + a video reference, and P-H3's image model with picture 1 left dense;
- block_keeps on real frames (resized by core's own _resize) and the node's wiring (blank slots skipped).
"""
import os
import sys
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
sys.path.insert(0, ROOT)

import comfy.ops  # noqa: E402
import comfy.patcher_extension  # noqa: E402
import comfy.ldm.minimax.model as mm  # noqa: E402
import h3_prune as hp  # noqa: E402

TINY = dict(hidden_size=64, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32,
            ffn_hidden_size=96, text_dim=48, timestep_input_dim=32, time_embed_hidden_size=64, time_embed_dim=32,
            rope_inv_freq_len=4, dtype=torch.float32, operations=comfy.ops.disable_weight_init)


def randomize(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        model.rope.inv_freq.copy_(1.0 / (100.0 ** (torch.arange(4, dtype=torch.float32) / 4)))
    return model.eval().requires_grad_(False)


def video_model():
    return randomize(mm.MiniMaxH3Model(**TINY))


def image_model():
    return randomize(mm.MiniMaxH3ImageModel(pdd_sigmas=[1.0, 0.5], **TINY))


def refs_av():
    g = torch.Generator().manual_seed(1)
    img = {"kind": "image", "latent_h": 4, "latent_w": 6, "latent": torch.randn((1, 24, 1, 4, 6), generator=g)}
    vid = {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 4, "ref_audio_t": 0,
           "latent": torch.randn((1, 24, 2, 4, 4), generator=g), "audio_latent": None}
    return [img, vid]


def inputs_av(refs):
    g = torch.Generator().manual_seed(2)
    x = [torch.randn((1, 24, 2, 4, 4), generator=g), torch.randn((1, 32, 2, 5), generator=g)]
    context = torch.randn((1, 7, 48), generator=g)
    payload = {"refs": refs, "cond_video_latents": [r["latent"] for r in refs], "cond_audio_latents": []}
    return x, torch.tensor([500.0]), context, payload


def run(model, wrapper, x, t, context, payload):
    opts = {}
    if wrapper is None:
        out = model._forward(x, t, context, opts, minimax_payload=payload)
    else:
        out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
            model._forward, model, [wrapper]).execute(x, t, context, opts, minimax_payload=payload)
    return out, opts["minimax_h3_layout"]


def shapes(refs):
    return [hp._shape(b) for b in refs if b["kind"] in hp.VISUAL]


def test_keep_all_is_bit_identical():
    model, refs = video_model(), refs_av()
    x, t, ctx, payload = inputs_av(refs)
    with torch.inference_mode():
        stock, dense = run(model, None, x, t, ctx, payload)
        for keeps in ([None, None], [torch.ones(6, dtype=torch.bool), torch.ones(8, dtype=torch.bool)]):
            out, lay = run(model, hp.PruneWrapper(keeps, shapes(refs)), x, t, ctx, payload)
            assert lay.seq_len == dense.seq_len
            for a, b in zip(stock, out):
                assert torch.equal(a, b)
    assert not hasattr(model, "_embed_and_pack") or "_embed_and_pack" not in model.__dict__


def test_pruned_rows_keep_positions():
    model, refs = video_model(), refs_av()
    x, t, ctx, payload = inputs_av(refs)
    k_img = torch.tensor([1, 0, 0, 1, 0, 1], dtype=torch.bool)
    k_vid = torch.tensor([0, 1, 0, 0, 0, 0, 1, 1], dtype=torch.bool)
    with torch.inference_mode():
        stock, dense = run(model, None, x, t, ctx, payload)
        out, lay = run(model, hp.PruneWrapper([k_img, k_vid], shapes(refs)), x, t, ctx, payload)
    assert isinstance(lay, hp.PrunedLayout)
    ref_segs = [(a, b) for a, b, k in dense.segments if k == "ref_img"]
    keep = torch.ones(dense.seq_len, dtype=torch.bool)
    keep[ref_segs[0][0]:ref_segs[0][1]] = k_img
    keep[ref_segs[1][0]:ref_segs[1][1]] = k_vid
    assert lay.seq_len == dense.seq_len - 8
    assert torch.equal(lay.position_ids, dense.position_ids[keep])
    sizes = {k: [] for _, _, k in dense.segments}
    for (a, b, k), (c, d, k2) in zip(dense.segments, lay.segments):
        assert k == k2
        sizes[k].append((b - a, d - c))
    assert sizes["ref_img"] == [(6, 3), (8, 3)], sizes
    assert all(n == m for k in ("text", "audio", "video") for n, m in sizes[k])
    assert out[0].shape == stock[0].shape and out[1].shape == stock[1].shape
    assert torch.isfinite(out[0]).all() and not torch.equal(out[0], stock[0])
    assert "_embed_and_pack" not in model.__dict__


def test_shape_mismatch_raises():
    model, refs = video_model(), refs_av()
    x, t, ctx, payload = inputs_av(refs)
    try:
        run(model, hp.PruneWrapper([None], shapes(refs[:1])), x, t, ctx, payload)
    except RuntimeError as e:
        assert "not the ones" in str(e)
    else:
        raise AssertionError("expected a RuntimeError")
    assert "_embed_and_pack" not in model.__dict__


def test_image_model_dense_first():
    model = image_model()
    g = torch.Generator().manual_seed(3)
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 4, "latent": torch.randn((1, 24, 1, 4, 4), generator=g)},
            {"kind": "image", "latent_h": 4, "latent_w": 6, "latent": torch.randn((1, 24, 1, 4, 6), generator=g)}]
    x = torch.randn((1, 24, 1, 4, 4), generator=g)
    ctx = torch.randn((1, 5, 48), generator=g)
    payload = {"refs": refs, "cond_video_latents": [r["latent"] for r in refs]}
    k2 = torch.tensor([0, 0, 1, 1, 0, 0], dtype=torch.bool)
    with torch.inference_mode():
        stock, dense = run(model, None, x, torch.tensor([500.0]), ctx, payload)
        same, _ = run(model, hp.PruneWrapper([None, None], shapes(refs)), x, torch.tensor([500.0]), ctx, payload)
        out, lay = run(model, hp.PruneWrapper([None, k2], shapes(refs)), x, torch.tensor([500.0]), ctx, payload)
    assert torch.equal(stock, same)
    assert [d - c for c, d, k in lay.segments if k == "ref_img"] == [4, 2]
    assert out.shape == stock.shape and torch.isfinite(out).all() and not torch.equal(out, stock)


def test_block_keeps_on_frames():
    g = torch.Generator().manual_seed(4)
    small = torch.rand((1, 3, 12, 18), generator=g)
    pic = torch.nn.functional.interpolate(small, size=(100, 150), mode="bilinear").permute(0, 2, 3, 1)
    clip = pic.repeat(9, 1, 1, 1)  # 9 frames, still: the conditioning used the first 5
    blocks = [{"kind": "image", "latent_t": 1, "latent_h": 4, "latent_w": 6},
              {"kind": "image", "latent_t": 1, "latent_h": 6, "latent_w": 10},
              {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 6}]
    keeps = hp.block_keeps(blocks, [pic, pic], [clip], drop=0.7, dense_first=True)
    assert keeps[0] is None                      # picture 1 dense
    assert keeps[1].shape == (3 * 5,)            # 96 x 160 px -> 3 x 5 tokens
    assert keeps[2].shape == (2 * 2 * 3,)        # 2 token frames of 2 x 3
    assert int(keeps[2].sum()) == round(0.3 * 12)


class _Patcher:
    def __init__(self):
        self.wrappers = {}

    def clone(self):
        return _Patcher()

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers[(kind, key)] = wrapper


def test_node_wiring():
    node = hp.MpiH3PruneRefs()
    base = _Patcher()
    refs = refs_av()
    positive = [[torch.zeros(1), {"minimax_refs": refs}]]
    assert node.doit(base, positive, False)[0] is base
    assert node.doit(base, [[torch.zeros(1), {}]], True)[0] is base
    blank = torch.zeros((1, 1, 1, 3))
    pic = torch.rand((1, 64, 96, 3))
    vid = torch.rand((5, 64, 64, 3))
    m = node.doit(base, positive, True, ref_image_1=blank, ref_image_2=pic, ref_video_1=vid)[0]
    (kind, key), wrapper = next(iter(m.wrappers.items()))
    assert kind == comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL and key == hp.KEY
    assert wrapper.expect == [(True, 1, 4, 6), (False, 2, 4, 4)]
    keeps = wrapper.keeps()
    assert keeps[0].shape == (6,) and keeps[1].shape == (8,)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

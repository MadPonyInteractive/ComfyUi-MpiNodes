"""CPU checks for flux3_prune on a tiny random FLUX 3 (Cubric Studio MPI-1748). No GPU, no weights; needs ComfyUI's
code (COMFYUI_DIR, default G:/ComfyUi/ComfyUI):

    G:/ComfyUi/python_embeded/python.exe -I tests/test_flux3_prune_model.py

- keep-all: output bit-identical to the stock forward, base path (ref_states) and in-forward path, flow map too;
- dropping every row of reference 2 on the in-forward path = the stock forward given reference 1 alone (the kept rows
  keep their rope ids, nothing else moves);
- dense_first ignores a mask on reference 1; a mismatched reference set raises; the model is left unpatched;
- token_keep on a real picture (a subject on a flat backdrop) and the node's wiring (blank slots skipped).
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
sys.path.insert(0, ROOT)

import comfy.options  # noqa: E402
comfy.options.enable_args_parsing()
import comfy.ops  # noqa: E402
import comfy.patcher_extension as pe  # noqa: E402
from comfy.ldm.flux3.model import Flux3  # noqa: E402
import flux3_prune as fp  # noqa: E402

torch.manual_seed(0)


def tiny(flow_map=False):
    model = Flux3(hidden_size=256, num_heads=2, depth=1, depth_single_blocks=2, flow_map=flow_map,
                  dtype=torch.float32, operations=comfy.ops.manual_cast)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return model.eval().requires_grad_(False)


X = torch.randn(1, 128, 6, 8)
CTX = torch.randn(1, 5, 20480)
REFS = [torch.randn(1, 128, 6, 8), torch.randn(1, 128, 5, 7)]
SHAPES = [tuple(r.shape[-2:]) for r in REFS]
TS = torch.tensor([0.6])
SIGMAS = torch.tensor([1.0, 0.6, 0.2, 0.0])


def opts(wrapper):
    o = {"sample_sigmas": SIGMAS}
    if wrapper is not None:
        pe.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "t", wrapper, o, is_model_options=False)
    return o


def run(model, wrapper, precomputed, refs=REFS):
    with torch.inference_mode():
        if precomputed:
            txt, rs = model.preprocess_conds(CTX, refs)
            return model(X, TS, None, transformer_options=opts(wrapper), txt_states=txt, ref_states=rs,
                         ref_shapes=[tuple(r.shape[-2:]) for r in refs])
        return model(X, TS, CTX, ref_latents=refs, transformer_options=opts(wrapper))


def wrapper(keeps, shapes=SHAPES):
    return fp.PruneWrapper(list(keeps), shapes)


def none_patched(model):
    return "ref_ids" not in model.__dict__ and "forward" not in model.emb_in["image_cond"].__dict__


def test_keep_all_is_bit_identical():
    for flow_map, precomputed in ((False, True), (False, False), (True, False)):
        model = tiny(flow_map)
        base = run(model, None, precomputed)
        all_rows = [torch.ones(h * w, dtype=torch.bool) for h, w in SHAPES]
        for keeps in ([None, None], all_rows):
            d = (run(model, wrapper(keeps), precomputed) - base).abs().max().item()
            assert d == 0.0, (flow_map, precomputed, d)
        assert none_patched(model)


def test_drop_a_whole_reference_equals_running_without_it():
    for flow_map in (False, True):
        model = tiny(flow_map)
        alone = run(model, None, False, refs=REFS[:1])
        drop2 = [None, torch.zeros(SHAPES[1][0] * SHAPES[1][1], dtype=torch.bool)]
        d = (run(model, wrapper(drop2), False) - alone).abs().max().item()
        assert d < 1e-5, (flow_map, d)


def test_partial_prune_changes_the_output_and_stays_finite():
    model = tiny()
    base = run(model, None, True)
    k = torch.ones(SHAPES[1][0] * SHAPES[1][1], dtype=torch.bool)
    k[::2] = False
    for precomputed in (True, False):
        out = run(model, wrapper([None, k]), precomputed)
        assert torch.isfinite(out).all() and (out - base).abs().max().item() > 0
    assert none_patched(model)


def test_min_tokens_skips_only_a_prune_that_crosses_it():
    # joint sequence: 6x8 image + 6x8 + 5x7 references + 5 text = 136 rows; half of reference 2 dropped -> 118
    k = torch.ones(SHAPES[1][0] * SHAPES[1][1], dtype=torch.bool)
    k[::2] = False
    for flow_map, precomputed in ((False, True), (False, False), (True, False)):
        model = tiny(flow_map)
        base = run(model, None, precomputed)
        pruned = run(model, wrapper([None, k]), precomputed)
        for floor, same_as in ((130, base), (136, base), (110, pruned), (200, pruned), (0, pruned)):
            w = fp.PruneWrapper([None, k], SHAPES, floor)
            d = (run(model, w, precomputed) - same_as).abs().max().item()
            assert d == 0.0, (flow_map, precomputed, floor, d)
        assert none_patched(model)


def test_dense_first_and_mismatch():
    calls = []
    real = fp.token_keep
    fp.token_keep = lambda image, h, w: calls.append((h, w)) or torch.zeros(h * w, dtype=torch.bool)
    try:
        keeps = fp.reference_keeps(SHAPES, [torch.zeros(1, 96, 128, 3), torch.zeros(1, 80, 112, 3)], dense_first=True)
    finally:
        fp.token_keep = real
    assert keeps[0] is None and calls == [SHAPES[1]], (keeps[0], calls)
    model = tiny()
    try:
        run(model, wrapper([None, None], shapes=[(6, 8), (4, 4)]), True)
        raise AssertionError("mismatched references were not refused")
    except RuntimeError as e:
        assert "not the ones in the conditioning" in str(e)
    assert none_patched(model)


def picture(h, w):
    """A textured disc on a flat grey backdrop, IMAGE [1, h, w, 3]."""
    g = torch.Generator().manual_seed(3)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    disc = ((yy - h / 2) ** 2 + (xx - w / 2) ** 2) < (min(h, w) / 4) ** 2
    img = torch.full((h, w), 0.5)
    img[disc] = torch.rand((h, w), generator=g)[disc]
    return img[None, :, :, None].expand(1, h, w, 3).contiguous()


def test_token_keep_on_a_picture():
    h, w = 25, 41  # odd token grid: the 2 x 2 expansion must be cropped
    keep = fp.token_keep(picture(h * 16, w * 16), h, w)
    assert keep.shape == (h * w,) and keep.dtype == torch.bool
    grid = keep.reshape(h, w)
    assert grid[h // 2, w // 2] and not grid[0, 0], "the disc kept, the flat corner dropped"
    assert 0.3 < 1 - keep.float().mean().item() < 0.95, keep.float().mean()


def test_node_wiring():
    blank = torch.zeros(1, 1, 1, 3)
    cond = [[torch.zeros(1, 5, 8), {"reference_latents": REFS}]]

    class Model:
        def clone(self):
            self.wrappers = {}
            return self

        def add_wrapper_with_key(self, kind, key, w):
            self.wrappers[key] = w

    m = Model()
    out, = fp.MpiFlux3PruneRefs().doit(m, cond, True, ref_image_0=picture(96, 128), ref_image_1=blank,
                                        ref_image_2=picture(80, 112))
    w = out.wrappers[fp.KEY]
    assert w.expect == SHAPES
    keeps = w._keeps.result()
    assert keeps[0] is None and keeps[1].numel() == SHAPES[1][0] * SHAPES[1][1]
    off = object()
    assert fp.MpiFlux3PruneRefs().doit(off, cond, False)[0] is off
    assert fp.MpiFlux3PruneRefs().doit(off, [[torch.zeros(1), {}]], True)[0] is off


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name, flush=True)
    print("all passed")

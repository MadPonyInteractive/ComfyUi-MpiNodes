"""CPU checks for qwen21_prune on a tiny random Qwen-Image 2.1 (Cubric Studio MPI-1755). No GPU, no weights; needs
ComfyUI's code (COMFYUI_DIR, default G:/ComfyUi/ComfyUI):

    G:/ComfyUi/python_embeded/python.exe -I tests/test_qwen21_prune_model.py

- keep-all: output bit-identical to the stock forward, with and without the prefix cache;
- a pruned forward is finite and different; the rebuilt segments are contiguous, text masks causal over the shorter
  prefix; the model is left unpatched;
- with the prefix cache on an explicit device, the filling step and the cached step both equal the uncached pruned
  forward (the cache is sized from the pruned prefix);
- a cache pre-sized by core (`prefix_cache` passed in, device auto) leaves the model unpruned;
- a mismatched reference set raises; the node's wiring (blank slots skipped, dense first).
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
import comfy.ldm.qwen_image21.model as qm  # noqa: E402
import qwen21_prune as qp  # noqa: E402

torch.manual_seed(0)


def tiny():
    model = qm.QwenImage21Transformer2DModel(in_channels=64, out_channels=64, num_layers=2, attention_head_dim=128,
                                             num_attention_heads=2, context_in_dim=64, dtype=torch.float32,
                                             operations=comfy.ops.manual_cast)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    return model.eval().requires_grad_(False)


X = torch.randn(1, 64, 6, 8)
CTX = torch.randn(1, 9, 64)
REFS = [torch.randn(1, 64, 6, 8), torch.randn(1, 64, 5, 7)]
SLOTS = [3, 6]
SHAPES = [tuple(r.shape[-2:]) for r in REFS]
TS = torch.tensor([0.6])


class Patcher:
    """What the prefix cache asks of the model patcher, on CPU."""

    def get_free_memory(self, device):
        return 1 << 40

    def is_dynamic(self):
        return False


def opts(wrapper, cache=None):
    o = {}
    if cache is not None:
        o["qwen_image21_cache"] = {"device": cache}
    if wrapper is not None:
        pe.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "t", wrapper, o, is_model_options=False)
    return o


def run(model, wrapper, cache=None, **kw):
    with torch.inference_mode():
        return model(X, TS, CTX, ref_latents=REFS, image_slots=SLOTS, transformer_options=opts(wrapper, cache), **kw)


def half():
    k = torch.ones(SHAPES[1][0] * SHAPES[1][1], dtype=torch.bool)
    k[::2] = False
    return k


def wrapper(keeps, shapes=SHAPES):
    return qp.PruneWrapper(list(keeps), shapes)


def unpatched(model):
    return "build_sequence" not in model.__dict__


def with_cache(model, on):
    model.current_patcher = Patcher()
    model.reset_prefix_cache(on)
    return model


def test_keep_all_is_bit_identical():
    model = tiny()
    base = run(model, None)
    for keeps in ([None, None], [torch.ones(h * w, dtype=torch.bool) for h, w in SHAPES]):
        d = (run(model, wrapper(keeps)) - base).abs().max().item()
        assert d == 0.0, d
    assert unpatched(model)


def test_partial_prune_and_segments():
    model = tiny()
    base = run(model, None)
    seen = {}
    real = qm.block_causal_attention

    def spy(segments, *a, **k):
        seen["segments"] = segments
        return real(segments, *a, **k)

    qm.block_causal_attention = spy
    try:
        out = run(model, wrapper([None, half()]))
    finally:
        qm.block_causal_attention = real
    assert torch.isfinite(out).all() and (out - base).abs().max().item() > 0
    segs = seen["segments"]
    total = CTX.shape[1] + SHAPES[0][0] * SHAPES[0][1] + int(half().sum()) + X.shape[-2] * X.shape[-1]
    assert segs[0][0] == 0 and all(a[1] == b[0] for a, b in zip(segs, segs[1:])) and segs[-1][1] == total, segs
    for s, e, m in segs:
        if m is not None:  # a text piece: sees everything before it, causal within itself
            assert m.shape == (e - s, e) and bool(m[:, :s].all()) and bool(m[:, s:].tril().eq(m[:, s:]).all())
    assert unpatched(model)


def test_prefix_cache_on_an_explicit_device():
    model = tiny()
    pruned = run(model, wrapper([None, half()]))
    for device in ("cpu", "gpu"):  # on a CPU run "gpu" stores on the compute device: the other branch of the cache
        with_cache(model, True)
        w = wrapper([None, half()])
        fill = run(model, w, device)
        cached = run(model, w, device)
        assert model.prefix_cache is not None, device
        for name, out in (("fill", fill), ("cached", cached)):
            d = (out - pruned).abs().max().item()
            assert d < 1e-5, (device, name, d)
        with_cache(model, False)
    assert unpatched(model)


def test_cache_keep_all_matches_stock_cache():
    model = with_cache(tiny(), True)
    stock = [run(model, None, "cpu"), run(model, None, "cpu")]
    with_cache(model, True)
    w = wrapper([None, None])
    kept = [run(model, w, "cpu"), run(model, w, "cpu")]
    for a, b in zip(stock, kept):
        assert (a - b).abs().max().item() == 0.0


def test_presized_cache_leaves_the_model_unpruned():
    model = tiny()
    base = run(model, None)
    calls = []

    class Spy(qp.PruneWrapper):
        def keeps(self):
            calls.append(1)
            return super().keeps()

    w = Spy([None, half()], SHAPES)
    with torch.inference_mode():
        out = w(type("E", (), {"class_obj": model, "__call__": lambda self, *a, **k: model._forward(*a)})(),
                X, TS, CTX, REFS, SLOTS, {}, prefix_cache=object())
    assert not calls and (out - base).abs().max().item() == 0.0
    assert unpatched(model)


def test_mismatch_raises():
    model = tiny()
    try:
        run(model, wrapper([None, None], shapes=[(6, 8), (4, 4)]))
        raise AssertionError("mismatched references were not refused")
    except RuntimeError as e:
        assert "not the ones in the conditioning" in str(e)
    assert unpatched(model)


def picture(h, w):
    """A textured disc on a flat grey backdrop, IMAGE [1, h, w, 3]."""
    g = torch.Generator().manual_seed(3)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    disc = ((yy - h / 2) ** 2 + (xx - w / 2) ** 2) < (min(h, w) / 4) ** 2
    img = torch.full((h, w), 0.5)
    img[disc] = torch.rand((h, w), generator=g)[disc]
    return img[None, :, :, None].expand(1, h, w, 3).contiguous()


def test_node_wiring():
    blank = torch.zeros(1, 1, 1, 3)
    cond = [[torch.zeros(1, 5, 8), {"reference_latents": REFS}]]

    class Model:
        def clone(self):
            self.wrappers = {}
            return self

        def add_wrapper_with_key(self, kind, key, w):
            self.wrappers[key] = w

    out, = qp.MpiQwen21PruneRefs().doit(Model(), cond, True, image_1=picture(96, 128), image_2=blank,
                                        image_3=picture(80, 112))
    w = out.wrappers[qp.KEY]
    assert w.expect == SHAPES
    keeps = w._keeps.result()
    assert keeps[0] is None and keeps[1].numel() == SHAPES[1][0] * SHAPES[1][1]
    assert 0 < int(keeps[1].sum()) < keeps[1].numel(), "the flat backdrop dropped, the disc kept"
    off = object()
    assert qp.MpiQwen21PruneRefs().doit(off, cond, False)[0] is off
    assert qp.MpiQwen21PruneRefs().doit(off, [[torch.zeros(1), {}]], True)[0] is off


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name, flush=True)
    print("all passed")

"""CPU check for MpiChainedWindowSampler: a chain of windows, each continuing from the finished end of the one before.
Real ComfyUI core (KSAMPLER, euler, NestedTensor, pack/unpack, inpaint masking), a fake model. Run with the engine's python:

    G:/ComfyUi/python_embeded/python.exe tests/test_chain_windowed.py

A frame-local model cannot tell a window from the whole clip, so a chain whose carried frames are held exactly equals
one pass: any difference is the node's own slicing, carry, masking or stitching. A recording guider then checks that
every window past the first really got the previous window's finished frames, held (mask 0), video and audio.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_step_windowed  # noqa: E402  (sets up ComfyUI core on sys.path)
from test_step_windowed import _Guider, _Noise, _parts  # noqa: E402

import comfy.samplers  # noqa: E402

_init = test_step_windowed._Wrap.__init__


def _wrap_init(self):
    """Masked sampling reads the model's scale_latent_inpaint, as core's BaseModel defines it."""
    _init(self)
    ms = self.inner_model.model_sampling
    self.inner_model.scale_latent_inpaint = lambda sigma, noise, latent_image, **k: ms.noise_scaling(
        sigma.reshape([sigma.shape[0]] + [1] * (len(noise.shape) - 1)), noise, latent_image)


test_step_windowed._Wrap.__init__ = _wrap_init
import comfy.utils  # noqa: E402
from comfy.nested_tensor import NestedTensor  # noqa: E402

import sampler  # noqa: E402


class _MaskGuider(_Guider):
    """_Guider that also packs a nested mask, as CFGGuider does, and records what each window was handed."""
    def __init__(self):
        self.calls = []

    def sample(self, noise, latent, smp, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None):
        self.calls.append((latent, denoise_mask))
        if getattr(denoise_mask, "is_nested", False):
            denoise_mask = torch.cat([m.expand(t.shape).reshape(t.shape[0], -1)
                                      for m, t in zip(denoise_mask.unbind(), latent.unbind())], dim=1)
        elif denoise_mask is not None and getattr(latent, "is_nested", False):
            raise AssertionError("a plain mask reached a nested latent")
        return super().sample(noise, latent, smp, sigmas, denoise_mask, callback, disable_pbar, seed)


def _run(samples, window, carry, mask=None, guider=None):
    sigmas = torch.linspace(1.0, 0.0, 9)
    latent = {"samples": samples}
    if mask is not None:
        latent["noise_mask"] = mask
    out, _, info = sampler.MpiChainedWindowSampler().doit(
        _Noise(), guider or _MaskGuider(), comfy.samplers.sampler_object("euler"), sigmas, latent, window, carry, 1)
    return out["samples"], info


def check_plan():
    # H3, 10 s at 960x1664 on a 16 GB card: 82 latent (277 frames), auto ceiling 42 latent, carry 12 (39 frames).
    assert sampler.plan_chain(82, 42, 12, 5) == [(0, 37), (25, 62), (50, 82)], sampler.plan_chain(82, 42, 12, 5)
    assert sampler.plan_chain(47, 72, 12, 5) == [(0, 47)]
    for grid, phase in ((5, 2), (1, 0)):
        for total in range(grid * 3 + phase, 200, grid):
            for window in range(grid * 4 + phase, 120):
                carry = 12 if grid == 5 else 7
                try:
                    spans = sampler.plan_chain(total, window, carry, grid)
                except ValueError:
                    assert ((window - phase) // grid) * grid + phase - carry < grid, (total, window)
                    continue
                cap = max(grid + phase, ((window - phase) // grid) * grid + phase)
                assert spans[0][0] == 0 and spans[-1][1] == total, (total, window, spans)
                for i, (s, e) in enumerate(spans):
                    assert s % grid == 0 and (e - s) % grid == phase and e - s <= cap, (total, window, spans)
                    if i:
                        assert spans[i - 1][1] - s == carry, (total, window, spans)
                        assert e > spans[i - 1][1], (total, window, spans)
    print("ok plan: legal lengths, exact carry, covers, under the ceiling")


def check_equals_one_pass(samples, label, mask=None):
    one, info1 = _run(samples, 10_000, 3, mask)
    chain, info = _run(samples, 12, 3, mask)
    assert info1.startswith("single pass"), info1
    assert int(info.split()[0]) > 1, info
    for a, b in zip(_parts(one), _parts(chain)):
        diff = (a - b).abs().max().item()
        assert diff < 1e-5, f"{label}: chain differs from one pass by {diff}"
    print(f"ok {label}: {info.split('.')[0]}")


def check_carry_is_held():
    """Window N+1 is handed window N's finished frames (video and audio) and told to keep them."""
    samples = NestedTensor([torch.randn(1, 4, 30, 3, 5), torch.randn(1, 8, 60)])
    context = NestedTensor([torch.ones(1, 1, 30, 3, 5), torch.ones(1, 1, 60)])
    context.unbind()[0][:, :, :4] = 0   # the Extend's own context: first 4 latent frames held
    context.unbind()[1][..., :8] = 0
    guider = _MaskGuider()
    out, info = _run(samples, 12, 3, context, guider)
    spans = eval(info.split("spans=")[1].split(" audio=")[0])
    audio_spans = eval(info.split("audio=")[1])
    out_v, out_a = out.unbind()
    in_v, in_a = samples.unbind()
    assert torch.allclose(out_v[:, :, :4], in_v[:, :, :4], atol=1e-5) and torch.allclose(out_a[..., :8], in_a[..., :8], atol=1e-5), \
        "the clip's own held context was not kept"
    assert len(guider.calls) == len(spans)
    for i in range(1, len(spans)):
        (s, e), (a0, a1) = spans[i], audio_spans[i]
        held, held_a = spans[i - 1][1] - s, audio_spans[i - 1][1] - a0
        assert held == 3 and held_a > 0, (held, held_a)
        latent, mask = guider.calls[i]
        lv, la = latent.unbind()
        mv, ma = mask.unbind()
        assert torch.equal(lv[:, :, :held], out_v[:, :, s:s + held]), f"window {i + 1}: video carry is not the finished frames"
        assert torch.equal(la[..., :held_a], out_a[..., a0:a0 + held_a]), f"window {i + 1}: audio carry is not the finished audio"
        assert (mv[:, :, :held] == 0).all() and (mv[:, :, held:] == 1).all(), f"window {i + 1}: video mask {mv[0, 0, :, 0, 0]}"
        assert (ma[..., :held_a] == 0).all() and (ma[..., held_a:] == 1).all(), f"window {i + 1}: audio mask"
    print(f"ok carry: {len(spans) - 1} windows each handed the previous one's finished frames, held")


if __name__ == "__main__":
    torch.manual_seed(0)
    check_plan()
    check_equals_one_pass(torch.randn(1, 4, 30, 3, 5), "video only")
    check_equals_one_pass(NestedTensor([torch.randn(1, 4, 30, 3, 5), torch.randn(1, 8, 60)]), "video + audio")
    ctx = NestedTensor([torch.ones(1, 1, 30, 3, 5), torch.ones(1, 1, 60)])
    ctx.unbind()[0][:, :, :4] = 0
    ctx.unbind()[1][..., :8] = 0
    check_equals_one_pass(NestedTensor([torch.randn(1, 4, 30, 3, 5), torch.randn(1, 8, 60)]),
                          "video + audio with a held context", ctx)
    check_carry_is_held()
    print("all chained-window checks passed")

"""CPU checks for loop.py, the seamless-loop wrappers for MiniMax H3 and LTX 2.5 (Cubric Studio MPI-1789).
No GPU, no weights; needs ComfyUI's code (COMFYUI_DIR, default G:/ComfyUi/ComfyUI):

    G:/ComfyUi/python_embeded/python.exe -I tests/test_video_loop.py

- an identity model through each wrapper gives the loop back unchanged (H3's tail = the loop's start);
- the padded view has the right length for the model (H3 17k+5 frames, LTX 24k+1) and the wrap point
  moves one unit per step, restarting when sigma rises (a split schedule keeps counting);
- keyframes / appended guides move with the rotation;
- Pad -> a frame-local fake decoder -> Trim gives exactly the loop's frames and sound, in order;
- a real tiny H3 runs through the wrapper; off = untouched everywhere.
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
sys.path.insert(0, ROOT)

import comfy.ops  # noqa: E402
import comfy.patcher_extension  # noqa: E402
from comfy.nested_tensor import NestedTensor  # noqa: E402
import loop as lp  # noqa: E402

UID = 0


def opts(kind, sigma, pad=1):
    global UID
    UID += 1
    return {"mpi_video_loop": {"kind": kind, "pad": pad, "uid": f"t{UID}"}, "sigmas": torch.tensor([sigma])}


# ── H3 ─────────────────────────────────────────────────────────────────────────

def h3_inputs(k=3):
    g = torch.Generator().manual_seed(0)
    frames = 17 * k + 5
    video = torch.randn((1, 4, 5 * k + 2, 2, 2), generator=g)
    audio = torch.randn((1, 8, 3, round(frames / 24 * 40)), generator=g)
    return video, audio


def test_h3_identity_round_trip_and_view_length():
    video, audio = h3_inputs(3)
    seen = {}

    def ident(x, timestep, context, transformer_options, **kw):
        seen["v"], seen["a"] = x[0], x[1]
        return [x[0].clone(), x[1].clone()]

    to = opts("h3", 1.0)
    n, na = 15, lp.h3_audio_span(3)
    for sig in (1.0, 0.8, 0.5, 0.3):
        to["sigmas"] = torch.tensor([sig])
        out = lp.h3_wrapper(ident, [video, audio], torch.tensor([sig * 1000]), None, to)
        assert torch.equal(out[0][:, :, :n], video[:, :, :n])
        assert torch.equal(out[0][:, :, n:], video[:, :, :2]), "tail = the loop's start"
        assert torch.equal(out[1][..., :na], audio[..., :na])
        assert out[0].shape == video.shape and out[1].shape == audio.shape
        # the view: one clip each side + the 2-latent tail = a 17(k+2)+5 frame clip
        assert seen["v"].shape[2] == 5 * (3 + 2) + 2
        assert seen["a"].shape[-1] == na + 2 * lp.h3_audio_span(1) + (audio.shape[-1] - na)


def test_h3_rotation_moves_each_step_and_restarts():
    video, audio = h3_inputs(3)
    firsts = []

    def rec(x, timestep, context, transformer_options, **kw):
        firsts.append(x[0][:, :, 5])   # first loop latent in the view (after one clip of padding)
        return [x[0].clone(), x[1].clone()]

    to = opts("h3", 1.0)
    for sig in (1.0, 0.9, 0.9, 0.6, 0.6, 0.3, 1.0, 0.5):   # repeats = cond/uncond calls; 1.0 again = a new run
        to["sigmas"] = torch.tensor([sig])
        lp.h3_wrapper(rec, [video, audio], None, None, to)
    want = [0, 1, 1, 2, 2, 0, 0, 1]   # step 3 % 3 clips = 0
    for f, s in zip(firsts, want):
        assert torch.equal(f, video[:, :, (-5 * s) % 15]), (s,)


def test_h3_keyframes_follow_the_rotation():
    video, audio = h3_inputs(3)
    got = []

    def rec(x, timestep, context, transformer_options, **kw):
        got.append([kf["resolved_frame_index"] for kf in kw["minimax_payload"]["keyframes"]])
        return [x[0].clone(), x[1].clone()]

    payload = {"keyframes": [{"resolved_frame_index": 0}, {"resolved_frame_index": 50}]}
    to = opts("h3", 1.0)
    for sig in (1.0, 0.7, 0.4):
        to["sigmas"] = torch.tensor([sig])
        lp.h3_wrapper(rec, [video, audio], None, None, to, minimax_payload=payload)
    assert got == [[17, 67], [34, 17 + (50 + 17) % 51], [51, 17 + (50 + 34) % 51]], got
    assert payload["keyframes"][0]["resolved_frame_index"] == 0, "the caller's payload is not touched"


def h3_fake_decode(lat):
    # frame-local: latent i -> 1 frame (i % 5 == 0) or 4 frames, each carrying latent i's mean
    frames = []
    for i in range(lat.shape[2]):
        frames += [lat[0, :, i].mean()] * (1 if i % 5 == 0 else 4)
    return torch.stack(frames).view(-1, 1, 1, 1)


def test_h3_pad_decode_trim_gives_one_loop():
    video, audio = h3_inputs(3)
    padded, info = lp.MpiVideoLoopPad().pad({"samples": NestedTensor([video, audio])}, "h3", True, 1)
    v, a = padded["samples"].unbind()
    assert v.shape[2] == 5 * 5 + 2
    imgs = h3_fake_decode(v)
    assert imgs.shape[0] == 17 * 5 + 5
    wave = a[0, 0, 0].repeat_interleave(10).view(1, 1, -1)   # 10 samples per audio latent
    out_i, out_a = lp.MpiVideoLoopTrim().trim(imgs, info, {"waveform": wave, "sample_rate": 400})
    assert torch.equal(out_i, h3_fake_decode(video[:, :, :15])), "exactly the loop's 51 frames, in order"
    na = lp.h3_audio_span(3)
    assert torch.equal(out_a["waveform"], audio[0, 0, 0, :na].repeat_interleave(10).view(1, 1, -1))


def test_h3_real_tiny_model_through_the_wrapper():
    import comfy.ldm.minimax.model as mm
    tiny = dict(hidden_size=64, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2, attention_head_dim=32,
                ffn_hidden_size=96, text_dim=48, timestep_input_dim=32, time_embed_hidden_size=64, time_embed_dim=32,
                rope_inv_freq_len=4, dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    model = mm.MiniMaxH3Model(**tiny)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        model.rope.inv_freq.copy_(1.0 / (100.0 ** (torch.arange(4, dtype=torch.float32) / 4)))
    model.eval().requires_grad_(False)
    x = [torch.randn((1, 24, 7, 4, 4), generator=g), torch.randn((1, 32, 2, 37), generator=g)]   # 22 frames
    ctx = torch.randn((1, 7, 48), generator=g)
    to = opts("h3", 0.5)
    with torch.inference_mode():
        out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
            model._forward, model, [lp.h3_wrapper]).execute(x, torch.tensor([500.0]), ctx, to, minimax_payload={})
    assert out[0].shape == x[0].shape and out[1].shape == x[1].shape
    assert torch.isfinite(out[0]).all() and torch.isfinite(out[1]).all()


# ── LTX 2.5 ────────────────────────────────────────────────────────────────────

def ltx_inputs(units=5, guides=0):
    g = torch.Generator().manual_seed(0)
    v = torch.randn((1, 8, 1 + 3 * units + guides, 2, 2), generator=g)   # 24k+1 frames (+ appended guides)
    a = torch.randn((1, 4, 1 + 25 * units, 3), generator=g)
    return v, a


def test_ltx_identity_round_trip_with_mask_and_timesteps():
    v, a = ltx_inputs(5, guides=1)
    seen = {}

    def ident(x, timestep, context, attn, fr, to, kf, **kw):
        seen.update(v=x[0], a=x[1], t=timestep, at=kw.get("a_timestep"), m=kw.get("denoise_mask"), kf=kf)
        return [x[0].clone(), x[1].clone()]

    to = opts("ltx", 1.0)
    for sig in (1.0, 0.9, 0.42):
        to["sigmas"] = torch.tensor([sig])
        mask = torch.ones(1, 1, v.shape[2], 2, 2)
        mask[:, :, 0] = 0
        mask[:, :, -1] = 0                         # the guide latent is pinned
        vt = (mask * sig).reshape(1, -1, 1)
        at = torch.full((1, a.shape[2], 1), sig)
        kf = torch.zeros(1, 3, 4, 2)
        kf[:, 0, :, 0], kf[:, 0, :, 1] = 120.0, 121.0   # a guide at the loop's last frame
        out = lp.ltx_wrapper(ident, [v, a], vt, None, None, 24, to, kf, denoise_mask=mask, a_timestep=at)
        assert torch.equal(out[0], v) and torch.equal(out[1], a)
        T = seen["v"].shape[2]
        assert T == 1 + 15 + 6 + 1, "head + loop + 1 s each side + the guide"
        assert seen["a"].shape[2] == 1 + 125 + 50
        assert seen["t"].shape[1] == T * 4 and seen["m"].shape[2] == T and seen["at"].shape[1] == seen["a"].shape[2]
        assert float(seen["t"][0, :4].abs().max()) == 0, "the head keeps its pinned timestep"
        assert float(seen["t"][0, -4:].abs().max()) == 0, "the guide latent stays pinned at the end"


def test_ltx_guides_move_with_the_rotation():
    v, a = ltx_inputs(5)
    got = []

    def rec(x, timestep, context, attn, fr, to, kf, **kw):
        got.append(int(kf[0, 0, 0, 0]))
        return [x[0].clone(), x[1].clone()]

    to = opts("ltx", 1.0)
    for sig in (1.0, 0.8, 0.6):
        to["sigmas"] = torch.tensor([sig])
        kf = torch.zeros(1, 3, 1, 2)
        kf[:, 0, :, 0] = 120.0      # loop frame 120 = the last frame (latent 14, offset 7)
        lp.ltx_wrapper(rec, [v, a], None, None, None, 24, to, kf)
    # shift su units -> latent (14 + 3su) % 15 after 3 pad latents
    assert got == [1 + 8 * (3 + 14) + 7, 1 + 8 * (3 + (14 + 3) % 15) + 7, 1 + 8 * (3 + (14 + 6) % 15) + 7], got


def ltx_fake_decode(lat):
    frames = []
    for i in range(lat.shape[2]):
        frames += [lat[0, :, i].mean()] * (1 if i == 0 else 8)
    return torch.stack(frames).view(-1, 1, 1, 1)


def test_ltx_pad_decode_trim_gives_one_loop():
    v, a = ltx_inputs(5)
    padded, info = lp.MpiVideoLoopPad().pad({"samples": NestedTensor([v, a])}, "ltx", True, 1)
    pv, pa = padded["samples"].unbind()
    imgs = ltx_fake_decode(pv)
    assert imgs.shape[0] == 1 + 8 * (15 + 6)
    # causal audio decode: latent 0 -> 1 mel frame, the rest 4; 5 samples per mel frame
    wave = torch.cat([pa[0, 0, :1, 0].repeat_interleave(5), pa[0, 0, 1:, 0].repeat_interleave(20)]).view(1, 1, -1)
    out_i, out_a = lp.MpiVideoLoopTrim().trim(imgs, info, {"waveform": wave, "sample_rate": 125})
    assert torch.equal(out_i, ltx_fake_decode(v)[1:]), "the 120 loop frames, head dropped"
    assert torch.equal(out_a["waveform"], a[0, 0, 1:, 0].repeat_interleave(20).view(1, 1, -1))
    # the LTX graph cuts its first decoded frame before the trim: the same 120 frames come out
    out_d, _ = lp.MpiVideoLoopTrim().trim(imgs[1:], info, None, head_dropped=1)
    assert torch.equal(out_d, out_i)


def test_pad_latent_op_crop_gives_the_loop_back():
    """Pad -> a latent op that keeps the frame count (here a 2x spatial repeat, like H3's 3D upscaler) -> Crop
    = that op on the loop alone, in the shape the graph had: H3's tail latents are the loop's own start again."""
    def up(x):
        return x.repeat_interleave(2, dim=-1).repeat_interleave(2, dim=-2) if x.dim() == 5 else x

    video, audio = h3_inputs(3)
    na = lp.h3_audio_span(3)
    video[:, :, 15:] = video[:, :, :2]                      # as the model wrapper leaves a looped latent
    audio[..., na:] = audio[..., :audio.shape[-1] - na]
    padded, info = lp.MpiVideoLoopPad().pad({"samples": NestedTensor([video, audio])}, "h3", True, 1)
    pv, pa = padded["samples"].unbind()
    (out,) = lp.MpiVideoLoopCrop().crop({"samples": NestedTensor([up(pv), pa])}, info)
    ov, oa = out["samples"].unbind()
    assert torch.equal(ov, up(video)) and torch.equal(oa, audio), "H3: the loop and its tail, op applied"

    v, a = ltx_inputs(5)
    padded, info = lp.MpiVideoLoopPad().pad({"samples": NestedTensor([v, a])}, "ltx", True, 1)
    pv, pa = padded["samples"].unbind()
    (out,) = lp.MpiVideoLoopCrop().crop({"samples": NestedTensor([up(pv), pa])}, info)
    ov, oa = out["samples"].unbind()
    assert torch.equal(ov, up(v)) and torch.equal(oa, a), "LTX: head latent + loop"
    (same,) = lp.MpiVideoLoopCrop().crop({"samples": "untouched"}, {"enabled": False})
    assert same == {"samples": "untouched"}


def test_ltx_length_check():
    v = torch.zeros(1, 8, 5, 2, 2)
    a = torch.zeros(1, 4, 20, 3)       # under one second of audio
    try:
        lp.ltx_geometry(v, a)
    except ValueError as e:
        assert "24k+1" in str(e)
    else:
        raise AssertionError("a clip under 1 s must refuse")


# ── Off, and the patch node ────────────────────────────────────────────────────

class FakePatcher:
    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self.wrappers = []

    def clone(self):
        c = FakePatcher()
        c.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
        return c

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.append((kind, key, fn))


def test_off_is_untouched_and_on_patches():
    m = FakePatcher()
    assert lp.MpiVideoLoop().patch(m, "h3", False, 1)[0] is m
    on = lp.MpiVideoLoop().patch(m, "ltx", True, 1)[0]
    assert on is not m and m.wrappers == [] and on.wrappers[0][2] is lp.ltx_wrapper
    assert on.model_options["transformer_options"]["mpi_video_loop"]["kind"] == "ltx"
    lat = {"samples": object()}
    out, info = lp.MpiVideoLoopPad().pad(lat, "h3", False, 1)
    assert out is lat and info == {"enabled": False}
    img, aud = torch.zeros(3, 2, 2, 3), {"waveform": torch.zeros(1, 1, 9)}
    ti, ta = lp.MpiVideoLoopTrim().trim(img, info, aud)
    assert ti is img and ta is aud


def test_windowed_samplers_see_a_looped_model():
    import sampler as sm

    class G:
        def __init__(self, m):
            self.model_patcher = m

    plain, on = FakePatcher(), lp.MpiVideoLoop().patch(FakePatcher(), "h3", True, 1)[0]
    assert not sm._looped(G(plain)) and sm._looped(G(on)), "a looped model is sampled in one pass, never windowed"


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
            n += 1
    print(f"{n} tests passed")

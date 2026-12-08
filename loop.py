"""Seamless loop video for MiniMax H3 and LTX 2.5 (Cubric Studio MPI-1789).

The clip is sampled as a circle: every model call sees the loop with a stretch of its own END
before it and of its own START after it, and that context is cropped off again after the call, so
the last frame is denoised as the neighbour of frame 0. The wrap point moves on one unit with
every sampling step; where it stays put, the motion picks up a jump there. Idea after Mobius
(arXiv 2502.20307, latent shift) and pxl-pshr/ComfyUI-MiniMaxH3-Loop; this is our own code.

No fresh noise is swapped into the padding: under a sampler that re-noises every step (H3's
lcm, LTX's euler_ancestral_cfg_pp) the swap over-noised the padding and drew a snap at every H3
block start and coloured specks on LTX. The padding is a plain copy of the loop.

Decode: MpiVideoLoopPad wraps the same context onto the finished latent, the graph's OWN
decoders decode it (so a graph keeps its VAE choice), and MpiVideoLoopTrim keeps one loop.

Geometry
  H3:  video latents in 17-frame clips of 5 latents (1+4+4+4+4 frames); a 17k+5 frame clip is
       5k+2 latents = k clips plus a 2-latent tail shaped like latents 0-1, filled with the loop's
       start. Audio is 40 latents/s on the LAST dim. Unit = one clip. Loop = 17k frames.
  LTX: causal VAE, latent 0 is ONE frame and every later latent 8; the audio latent is causal the
       same way (latent 0 = 1 mel frame, then 4; 25 latents/s, on dim 2). Latent 0 of both
       streams stays at the front, latents 1.. are the loop. Unit = 3 video latents = 24 frames =
       1 s = 25 audio latents. Length 24k+1 frames at 24 fps; loop = 24k frames. Appended guide
       latents (LTXVAddGuide) ride after the loop untouched; their keyframe times are moved.
"""
import uuid

import torch

import comfy.patcher_extension  # type: ignore

H3_CLIP = 5            # video latents per 17-frame clip
H3_TAIL = 2            # 17k+5 frames = 5k+2 latents
H3_FRAMES = 17
H3_AUDIO_PER_CLIP = 17 * 40 / 24
LTX_UNIT_V = 3         # video latents per second
LTX_UNIT_A = 25        # audio latents per second
LTX_FRAMES = 8         # pixel frames per video latent after latent 0

KINDS = ["h3", "ltx"]

# rotation counters, keyed by the patch's uid: model options are copied between sampler calls
# (LTXVNormalizingSampler runs SamplerCustomAdvanced twice), a module dict survives that
_STEPS = {}


def wrap_pad(x, before, after, dim):
    """x as periodic along dim, extended by `before` and `after` entries (tiles when needed)."""
    n = x.shape[dim]
    if n == 0:
        raise ValueError("Video loop: the clip is too short to loop")
    lead = -(-before // n)
    reps = lead + 1 + -(-after // n)
    return torch.cat([x] * reps, dim=dim).narrow(dim, lead * n - before, before + n + after)


def step_count(uid, sigma):
    """Sampling step index from the sigmas this patch has seen: +1 each time sigma falls, back to 0
    when it rises (a new run). Not a schedule lookup, which restarts at 0 on every chunk of a
    sampler that splits its schedule."""
    s = float(sigma.flatten()[0])
    st = _STEPS.setdefault(uid, {"last": None, "n": 0})
    if st["last"] is None or s > st["last"] + 1e-7:
        st["n"] = 0
    elif s < st["last"] - 1e-7:
        st["n"] += 1
    st["last"] = s
    return st["n"]


# ── H3 ─────────────────────────────────────────────────────────────────────────

def h3_audio_span(clips):
    return round(clips * H3_AUDIO_PER_CLIP)


def h3_geometry(video, audio):
    n = video.shape[2] - H3_TAIL
    clips = n // H3_CLIP
    if clips < 1 or n % H3_CLIP:
        raise ValueError(f"H3 Loop needs a length of 17k+5 frames (22, 39, 56, ... 107, 158); got {video.shape[2]} video latents")
    na = h3_audio_span(clips)
    return n, clips, na, audio.shape[-1] - na


def h3_wrapper(executor, x, timestep, context, transformer_options, **kwargs):
    opt = transformer_options["mpi_video_loop"]
    video, audio = x[0], x[1]
    n, clips, na, atail = h3_geometry(video, audio)
    pad = opt["pad"]
    pv, pa = pad * H3_CLIP, h3_audio_span(pad)
    shift = step_count(opt["uid"], transformer_options["sigmas"]) % clips
    sv, sa = shift * H3_CLIP, h3_audio_span(shift)

    V = lambda t: wrap_pad(t[:, :, :n].roll(sv, dims=2), pv, pv + H3_TAIL, 2)
    A = lambda t: wrap_pad(t[..., :na].roll(sa, dims=-1), pa, pa + atail, -1)
    args = dict(kwargs)
    payload = kwargs.get("minimax_payload")
    if payload and payload.get("keyframes"):
        # first frame / guide anchors sit at timeline frames: move each to where its loop frame
        # lands in this rotated, padded view
        frames = clips * H3_FRAMES
        kfs = [dict(kf, resolved_frame_index=pad * H3_FRAMES + (kf["resolved_frame_index"] + shift * H3_FRAMES) % frames)
               for kf in payload["keyframes"]]
        args["minimax_payload"] = dict(payload, keyframes=kfs)
    if kwargs.get("denoise_mask") is not None:
        args["denoise_mask"] = V(kwargs["denoise_mask"])
    if kwargs.get("audio_denoise_mask") is not None:
        args["audio_denoise_mask"] = A(kwargs["audio_denoise_mask"])

    out = executor([V(video), A(audio)], timestep, context, transformer_options, **args)
    v = out[0][:, :, pv:pv + n].roll(-sv, dims=2)
    a = out[1][..., pa:pa + na].roll(-sa, dims=-1)
    return [wrap_pad(v, 0, H3_TAIL, 2), wrap_pad(a, 0, atail, -1)]


# ── LTX 2.5 ────────────────────────────────────────────────────────────────────

def ltx_geometry(video, audio):
    # loop length from the AUDIO latent: the video one may carry appended guide latents
    units = (audio.shape[2] - 1) // LTX_UNIT_A
    n, na = units * LTX_UNIT_V, units * LTX_UNIT_A
    if units < 1 or video.shape[2] < 1 + n:
        raise ValueError(f"LTX Loop needs a length of 24k+1 frames at 24 fps (25, 49, 73, 97, 121, ...); "
                         f"got {video.shape[2]} video latents, {audio.shape[2]} audio latents")
    return n, units, na, audio.shape[2] - 1 - na


def ltx_lay(t, dim, n, shift, pb, pa):
    # [head(1), loop(n), tail] -> [head, loop rolled by shift and wrapped by pb / pa + tail]
    tail = t.shape[dim] - 1 - n
    loop = t.narrow(dim, 1, n).roll(shift, dims=dim)
    return torch.cat([t.narrow(dim, 0, 1), wrap_pad(loop, pb, pa + tail, dim)], dim=dim)


def ltx_unlay(o, dim, n, shift, pb, tail):
    loop = o.narrow(dim, 1 + pb, n).roll(-shift, dims=dim)
    return torch.cat([o.narrow(dim, 0, 1), wrap_pad(loop, 0, tail, dim)], dim=dim)


def ltx_lay_video(t, dim, n, shift, pb, pa):
    # the main 1 + n latents laid out; appended guide latents kept after them untouched
    rest = t.narrow(dim, 1 + n, t.shape[dim] - 1 - n)
    return torch.cat([ltx_lay(t.narrow(dim, 0, 1 + n), dim, n, shift, pb, pa), rest], dim=dim)


def ltx_unlay_video(o, dim, n, shift, pb, pa):
    L = 1 + pb + n + pa
    return torch.cat([ltx_unlay(o.narrow(dim, 0, L), dim, n, shift, pb, 0), o.narrow(dim, L, o.shape[dim] - L)], dim=dim)


def ltx_lay_timestep(t, t_len, fn):
    # a per-token timestep (from a denoise mask) is [B, T*rest, ...]: lay it out along T
    if not torch.is_tensor(t) or t.dim() < 2 or t.shape[1] <= 1:
        return t
    shp = t.shape
    t = t.reshape(shp[0], t_len, shp[1] // t_len, *shp[2:])
    return fn(t, 1).reshape(shp[0], -1, *shp[2:])


def ltx_move_guides(kf, n, sv, pvb):
    # appended guides sit at absolute pixel frames: move each to where its loop frame lands. Loop
    # frame f (1..8n; 8n is also the frame before loop frame 1) is in loop latent (f-1)//8 at
    # offset (f-1)%8. Frame-0 guides (the head) stay put.
    kf = kf.clone()
    f = kf[:, 0, :, 0].round().long()
    j, o = (f - 1) // LTX_FRAMES, (f - 1) % LTX_FRAMES
    new = 1 + LTX_FRAMES * (pvb + (j + sv) % n) + o
    delta = torch.where(f >= 1, new - f, torch.zeros_like(f)).to(kf.dtype)
    kf[:, 0, :, :] += delta.unsqueeze(-1)
    return kf


def ltx_wrapper(executor, x, timestep, context, attention_mask, frame_rate, transformer_options, keyframe_idxs=None, **kwargs):
    opt = transformer_options["mpi_video_loop"]
    video, audio = x[0], x[1]
    n, units, na, atail = ltx_geometry(video, audio)
    P = opt["pad"]
    su = step_count(opt["uid"], transformer_options["sigmas"]) % units
    pvb = pva = P * LTX_UNIT_V
    pab = paa = P * LTX_UNIT_A
    sv, sa = su * LTX_UNIT_V, su * LTX_UNIT_A

    V = lambda t, dim: ltx_lay_video(t, dim, n, sv, pvb, pva)
    A = lambda t, dim: ltx_lay(t, dim, na, sa, pab, paa)
    args = dict(kwargs)
    if kwargs.get("denoise_mask") is not None:
        args["denoise_mask"] = V(kwargs["denoise_mask"], 2)
    if kwargs.get("audio_denoise_mask") is not None:
        args["audio_denoise_mask"] = A(kwargs["audio_denoise_mask"], 2)
    # LTXAVModel.forward splits the (video, audio) timestep pair BEFORE this wrapper: the video
    # one arrives as `timestep`, the audio one as kwargs["a_timestep"]
    timestep = ltx_lay_timestep(timestep, video.shape[2], V)
    if kwargs.get("a_timestep") is not None:
        args["a_timestep"] = ltx_lay_timestep(kwargs["a_timestep"], audio.shape[2], A)
    if keyframe_idxs is not None and keyframe_idxs.shape[2] > 0:
        keyframe_idxs = ltx_move_guides(keyframe_idxs, n, sv, pvb)

    out = executor([V(video, 2), A(audio, 2)], timestep, context, attention_mask, frame_rate,
                   transformer_options, keyframe_idxs, **args)
    return [ltx_unlay_video(out[0], 2, n, sv, pvb, pva), ltx_unlay(out[1], 2, na, sa, pab, atail)]


# ── Nodes ──────────────────────────────────────────────────────────────────────

class MpiVideoLoop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "kind": (KINDS, {"tooltip": "h3 = MiniMax H3 (length 17k+5, loop 17k frames); ltx = LTX 2.5 (length 24k+1 at 24 fps, loop 24k frames)."}),
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off returns the model untouched."}),
            "pad": ("INT", {"default": 1, "min": 1, "max": 4, "tooltip": "Units of wrapped context on each side (H3: 17-frame clips, LTX: seconds). Each adds sampling time."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = ("Sample the clip as a seamless loop: its end is wrapped onto its start at every step and the wrap "
                   "point moves on each step. Put it on every sampling stage's model and decode through "
                   "Mpi Video Loop Pad -> your decoders -> Mpi Video Loop Trim.")

    def patch(self, model, kind, enabled, pad):
        if not enabled:
            return (model,)
        model = model.clone()
        model.model_options["transformer_options"]["mpi_video_loop"] = {"kind": kind, "pad": pad, "uid": uuid.uuid4().hex}
        wrapper = h3_wrapper if kind == "h3" else ltx_wrapper
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "mpi_video_loop", wrapper)
        return (model,)


class MpiVideoLoopPad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The finished audio+video latent of a looped run."}),
            "kind": (KINDS,),
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off passes the latent through."}),
            "pad": ("INT", {"default": 1, "min": 1, "max": 4, "tooltip": "Wrapped context decoded on each side, so the decoder never starts or ends inside the loop."}),
        }}

    RETURN_TYPES = ("LATENT", "LOOP_INFO")
    RETURN_NAMES = ("samples", "loop_info")
    FUNCTION = "pad"
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = "Wrap context onto a looped latent before your own video and audio decoders; Mpi Video Loop Trim keeps one loop after them."

    def pad(self, samples, kind, enabled, pad):
        if not enabled:
            return (samples, {"enabled": False})
        from comfy.nested_tensor import NestedTensor  # type: ignore
        video, audio = samples["samples"].unbind()
        if kind == "h3":
            n, clips, na, _ = h3_geometry(video, audio)
            pv, pa = pad * H3_CLIP, h3_audio_span(pad)
            v = wrap_pad(video[:, :, :n], pv, pv + H3_TAIL, 2)
            a = wrap_pad(audio[..., :na], pa, pa, -1)
            info = {"enabled": True, "kind": kind, "frame_start": H3_FRAMES * pad, "frames": H3_FRAMES * clips,
                    "audio_len": a.shape[-1], "audio_start": pa, "audio_n": na, "causal": False,
                    "latent": {"v": (pv, n, video.shape[2], 2), "a": (pa, na, audio.shape[-1], audio.dim() - 1)}}
        else:
            n, units, na, _ = ltx_geometry(video, audio)
            pv, pa = pad * LTX_UNIT_V, pad * LTX_UNIT_A
            v = torch.cat([video[:, :, :1], wrap_pad(video[:, :, 1:1 + n], pv, pv, 2)], dim=2)
            a = torch.cat([audio[:, :, :1], wrap_pad(audio[:, :, 1:1 + na], pa, pa, 2)], dim=2)
            info = {"enabled": True, "kind": kind, "frame_start": 1 + LTX_FRAMES * pv, "frames": LTX_FRAMES * n,
                    "audio_len": a.shape[2], "audio_start": 1 + pa, "audio_n": na, "causal": True,
                    "latent": {"v": (1 + pv, n, video.shape[2], 2), "a": (1 + pa, na, audio.shape[2], 2)}}
        out = {k: v_ for k, v_ in samples.items() if k not in ("samples", "noise_mask")}
        out["samples"] = NestedTensor([v, a])
        return (out, info)


class MpiVideoLoopTrim:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "loop_info": ("LOOP_INFO",),
        }, "optional": {
            "audio": ("AUDIO",),
            "head_dropped": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "Frames the graph already cut off the FRONT of the decoded clip before this node (LTX graphs drop their first frame)."}),
        }}

    RETURN_TYPES = ("IMAGE", "AUDIO")
    FUNCTION = "trim"
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = "Keep exactly one loop of the frames and sound decoded from Mpi Video Loop Pad's latent."

    def trim(self, images, loop_info, audio=None, head_dropped=0):
        if not loop_info.get("enabled"):
            return (images, audio)
        s = loop_info["frame_start"] - head_dropped
        if s < 0:
            raise ValueError(f"Video Loop Trim: {head_dropped} frames dropped before it, but the loop starts at frame {loop_info['frame_start']}")
        images = images[s:s + loop_info["frames"]]
        if audio is not None:
            w = audio["waveform"]
            W, T = w.shape[-1], loop_info["audio_len"]
            if loop_info["causal"] and W % (4 * T - 3) == 0:
                # LTX causal audio: latent 0 = 1 mel frame, the rest 4 each
                h = W // (4 * T - 3)
                s0, ln = (4 * loop_info["audio_start"] - 3) * h, 4 * loop_info["audio_n"] * h
            else:
                h = W // T
                s0, ln = loop_info["audio_start"] * h, loop_info["audio_n"] * h
            audio = dict(audio, waveform=w[..., s0:s0 + ln])
        return (images, audio)


class MpiVideoLoopCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "Mpi Video Loop Pad's latent after a latent op that keeps its frame count (H3's 3D latent upscaler)."}),
            "loop_info": ("LOOP_INFO",),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "crop"
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = ("Undo Mpi Video Loop Pad on a LATENT: keep the loop and give back the shape it had before the pad "
                   "(H3's two tail latents and LTX's head latent included). Wrap a temporal latent op in Pad -> op -> Crop "
                   "so it sees the loop's wrap instead of a start and an end.")

    def crop(self, samples, loop_info):
        if not loop_info.get("enabled"):
            return (samples,)
        from comfy.nested_tensor import NestedTensor  # type: ignore
        video, audio = samples["samples"].unbind()
        out_parts = []
        for x, (start, n, size, dim) in ((video, loop_info["latent"]["v"]), (audio, loop_info["latent"]["a"])):
            dim = dim if dim >= 0 else x.dim() + dim
            head = 1 if loop_info["causal"] else 0
            core = x.narrow(dim, start, n)
            if head:
                core = torch.cat([x.narrow(dim, 0, 1), core], dim=dim)
            # what the loop had past its last frame (H3's tail latents) is its own start, as the model wrapper returns it
            tail = size - head - n
            out_parts.append(torch.cat([core, wrap_pad(core.narrow(dim, head, n), 0, tail, dim).narrow(dim, n, tail)], dim=dim)
                             if tail > 0 else core)
        out = {k: v for k, v in samples.items() if k not in ("samples", "noise_mask")}
        out["samples"] = NestedTensor(out_parts)
        return (out,)


NODE_CLASS_MAPPINGS = {
    "MpiVideoLoop": MpiVideoLoop,
    "MpiVideoLoopPad": MpiVideoLoopPad,
    "MpiVideoLoopTrim": MpiVideoLoopTrim,
    "MpiVideoLoopCrop": MpiVideoLoopCrop,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MpiVideoLoop": "Mpi Video Loop",
    "MpiVideoLoopPad": "Mpi Video Loop Pad",
    "MpiVideoLoopTrim": "Mpi Video Loop Trim",
    "MpiVideoLoopCrop": "Mpi Video Loop Crop",
}

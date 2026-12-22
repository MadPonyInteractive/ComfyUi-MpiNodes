"""MpiH3EncodeVideoFile: a video FILE into a MiniMax H3 AV latent, 17 frames in RAM at a time (Cubric Studio MPI-2024).

Mpi Load Video -> pad -> crop -> Mpi H3 Encode AV kept the clip as float32 pictures three times over in ComfyUI's
cache: ~45-55 GB for a 30 s 720p clip, out of memory at 60 s on a 64 GB PC. This node decodes a clip of frames, encodes
it, drops it.

Its own module, like decode_save.py: scripts/engine-drift.mjs in Cubric Studio treats a changed module as a change to
every class in it.
"""
import os
import subprocess
import tempfile

from .h3 import audio_at_vae_rate, latent_frames
from .help_funcs import crop_offset, find_ffmpeg, resolve_input_file, round_to_multiple
from .video import _decode_cmd, _probe_video_meta


def read_clips(ffmpeg, path, w, h, n, force_rate=0.0):
    """Yield the video's frames as uint8 [f, h, w, 3], `n` at a time (the last one may be shorter).

    The loaders' own decode command, so frame i here is Mpi Load Video's frame i."""
    import numpy as np  # type: ignore
    import torch  # type: ignore

    frame_bytes = w * h * 3
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(_decode_cmd(ffmpeg, path, force_rate), stdout=subprocess.PIPE, stderr=err)
        try:
            while True:
                buf = proc.stdout.read(frame_bytes * n)
                f = len(buf) // frame_bytes
                if f:
                    yield torch.from_numpy(np.frombuffer(buf, np.uint8, f * frame_bytes).reshape(f, h, w, 3).copy())
                if f < n:
                    break
            if proc.wait() != 0:
                err.seek(0)
                raise RuntimeError("[MpiH3EncodeVideoFile] ffmpeg decode failed:\n"
                                   + err.read().decode("utf-8", "replace")[-2000:])
        finally:
            # Also the early exits: enough frames read, Stop, an error in the encode.
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()


def held_to(clips, length, n):
    """Exactly `length` frames in clips of `n`: a longer source is cut, a shorter one holds its last frame."""
    import torch  # type: ignore

    done, last = 0, None
    for clip in clips:
        clip = clip[:length - done]
        last = clip[-1:].clone()
        if len(clip) < n and done + len(clip) < length:  # the source ended inside this clip
            clip = torch.cat([clip, last.expand(min(n, length - done) - len(clip), -1, -1, -1)])
        done += len(clip)
        yield clip
        if done >= length:
            return
    if last is None:
        raise RuntimeError("[MpiH3EncodeVideoFile] ffmpeg decoded no frames.")
    while done < length:
        f = min(n, length - done)
        done += f
        yield last.expand(f, -1, -1, -1)


def h3_encode_clips(vae, clips):
    """The H3 video VAE's latent of the clip whose frames `clips` hands out `clip_length` at a time.

    The same loop as `MiniMaxH3VideoVAE.encode_temporal` + `encode` (comfy/ldm/minimax/vae.py), fed from an iterator
    instead of one tensor. The encoder has no state and no overlap between its 17-frame clips, so the latent is
    `vae.encode`'s bit for bit and there is no seam at a clip's edge, on a hard cut either
    (tests/test_encode_stream.py pins it against the installed core)."""
    import comfy.model_management as mm  # type: ignore
    import torch  # type: ignore

    model = vae.first_stage_model
    n = model.clip_length
    z = []
    with mm.cuda_device_context(vae.device):
        for frames in clips:
            x = frames.movedim(-1, 0).unsqueeze(0).to(torch.float32).div_(255.0)
            if not z:
                need = vae.memory_used_encode((1, 3, n) + tuple(x.shape[-2:]), vae.vae_dtype)
                mm.load_models_gpu([vae.patcher], memory_required=need, force_full_load=vae.disable_offload)
            mm.throw_exception_if_processing_interrupted()
            x = vae.process_input(x).to(vae.vae_dtype).to(vae.device)
            if x.shape[2] < n:
                x = torch.cat([x, x[:, :, -1:].repeat(1, 1, n - x.shape[2], 1, 1)], dim=2)
            z.append(model._adaptive_encode(model._normalize_pixels(x)).to(vae.output_device))
        moments = torch.cat(z, dim=2)
        if model.token_drop > 0:
            moments = moments[:, :, :-model.token_drop]
        mean = torch.chunk(moments.float(), 2, dim=1)[0]
        mean = ((mean - model.latents_mean.view(1, -1, 1, 1, 1).to(mean))
                / model.latents_std.view(1, -1, 1, 1, 1).to(mean))
    # Contiguous like `vae.encode`'s copy: in the encoder's own layout the same values round differently in the next GPU
    # node, and the finished upscale is no longer the same video.
    return mean.to(dtype=vae.vae_output_dtype()).contiguous()


class MpiH3EncodeVideoFile:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE", {"tooltip": "The H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "The H3 audio VAE."}),
                "path": ("STRING", {"forceInput": True, "tooltip": "The video file: Mpi Load Video's path output. Give that loader a small max_side, so it only counts the frames and reads the sound."}),
                "audio": ("AUDIO", {"tooltip": "The clip's soundtrack, already as long as `length`. Resampled to the audio VAE's own rate if it does not already match."}),
                "length": ("INT", {"default": 73, "min": 5, "max": 1000000, "tooltip": "Frames to encode, on H3's 17k+5 grid (5, 22, 39, 56, 73, ...). A longer video is cut; a shorter one holds its last frame."}),
                "force_rate": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 240.0, "step": 0.01, "tooltip": "Resample the video to this frame rate while decoding, as Mpi Load Video does; set the same value there. 0 = keep the source rate. H3 works at 24."}),
                "divisible_by": ("INT", {"default": 32, "min": 16, "max": 256, "step": 16, "tooltip": "Each side is cropped, centred, down to a multiple of this."}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    CATEGORY = "MpiNodes/Utils"
    DESCRIPTION = (
        "Mpi Load Video + Mpi Crop + Mpi H3 Encode AV for a long clip: reads the video file 17 frames at a time, "
        "encodes each piece with the MiniMax H3 VAE and drops it, so RAM stays the same at any length. The H3 encoder "
        "works on 17 frames at a time anyway, so the latent is the one Mpi H3 Encode AV gives, with no seams."
    )
    FUNCTION = "doit"

    def doit(self, vae, audio_vae, path, audio, length, force_rate=24.0, divisible_by=32):
        import comfy.nested_tensor  # type: ignore

        model = getattr(vae, "first_stage_model", None)
        if not hasattr(model, "encode_temporal") or not hasattr(model, "encoder"):
            raise ValueError("[MpiH3EncodeVideoFile] this needs the MiniMax H3 video VAE, with its encoder.")
        if length % 17 != 5:
            raise ValueError(f"[MpiH3EncodeVideoFile] {length} frames is not on H3's 17k+5 grid (5, 22, 39, 56, 73, ...).")
        file = resolve_input_file(path)
        ffmpeg = find_ffmpeg()
        if not file or not os.path.isfile(file) or not ffmpeg:
            raise FileNotFoundError(f"[MpiH3EncodeVideoFile] cannot read the video: {path}")
        w, h, _ = _probe_video_meta(ffmpeg, file)
        cw = round_to_multiple(w, divisible_by, round=False)
        ch = round_to_multiple(h, divisible_by, round=False)
        x, y = crop_offset(w, cw, "center", "x"), crop_offset(h, ch, "center", "y")

        n = model.clip_length
        source = read_clips(ffmpeg, file, w, h, n, force_rate)
        try:
            video_z = h3_encode_clips(vae, (c[:, y:y + ch, x:x + cw] for c in held_to(source, length, n)))
        finally:
            source.close()
        assert latent_frames(video_z.shape[2]) == length

        waveform, _ = audio_at_vae_rate(audio, audio_vae)
        audio_z = audio_vae.encode(waveform[:1].movedim(1, -1))
        return ({"samples": comfy.nested_tensor.NestedTensor((video_z, audio_z))},)

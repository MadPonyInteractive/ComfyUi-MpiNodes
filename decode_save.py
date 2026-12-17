"""MpiDecodeSaveVideo: VAE Decode + Clear Vram + Save Video in one streamed pass (Cubric Studio MPI-1857).

A ComfyUI IMAGE is the whole clip. The upscale graphs decoded the whole latent into one float32 IMAGE (45 MB per frame
at 2560x1472, cached by ComfyUI), then MpiSaveVideo built the whole uint8 clip (11 MB per frame): an 8 s H3 upscale
ran a 62 GB Pod out of memory. This node decodes a chunk, encodes it, drops it.

Lives in its own module on purpose: scripts/engine-drift.mjs in Cubric Studio treats a changed module-level helper as
a change to EVERY class in the file, so adding these to video.py would stale the smoke evidence of every graph that
loads any node there. MpiSaveVideo's own code is untouched; `_save_video_cmd` below is a copy of its command builder,
and tests/test_save_video_cmd.py pins the two to the same list.
"""
import os
import subprocess
import tempfile

import folder_paths  # type: ignore

from .help_funcs import find_ffmpeg
from .video import AUDIO_BITRATE, _audio_has_samples, _write_wav


def _save_video_cmd(ffmpeg, w, h, fps, out_path, rgba=False, wav_path=None, truncate_to_audio=False, n_frames=0):
    """The ffmpeg command that encodes raw frames from stdin (+ an optional wav) to `out_path`.

    A copy of the command MpiSaveVideo builds inline (video.py, left untouched), so the two encode the same bytes the
    same way.
    `rgba` = a transparent .webm (VP9 yuva420p, Opus sound); `n_frames` is the picture's length, which caps
    the sound to it. tests/test_save_video_cmd.py pins the exact lists."""
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-pix_fmt", "rgba" if rgba else "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
    ]
    if wav_path:
        a_codec = ["-c:a", "libopus", "-b:a", "160k"] if rgba else ["-c:a", "aac", "-b:a", AUDIO_BITRATE]
        cmd += ["-i", wav_path, "-map", "0:v", "-map", "1:a", *a_codec]
        if truncate_to_audio:
            # Bare -shortest: end at whichever stream ends first. Short
            # audio trims the video down to the audio length.
            cmd += ["-shortest"]
        else:
            # Hard-cap the output to the VIDEO's exact duration. -apad
            # pads short audio with silence up to that -t; -t trims audio
            # that runs longer than the video. Either way output length =
            # video length. (apad+shortest alone let longer audio drag
            # the clip out with a frozen last frame.)
            vid_dur = n_frames / float(fps) if fps else 0.0
            cmd += ["-af", "apad", "-t", f"{vid_dur:.6f}"]

    if rgba:
        # VP9 is the codec the app's player shows alpha from (Extract's WebM).
        # 4:2:0 also needs even sides, same crop as the mp4 path.
        cmd += [
            "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p",
            "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
            "-crf", "20", "-b:v", "0", "-row-mt", "1",
            "-deadline", "good", "-cpu-used", "4",
            out_path,
        ]
    else:
        cmd += [
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            # libx264/yuv420p require even dimensions; crop off the odd
            # last row/column so 2899x806 etc. don't fail to open the encoder.
            "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
            "-preset", "fast", "-crf", "18",
            "-movflags", "+faststart",
            out_path,
        ]
    return cmd


def h3_decode_parts(model, z):
    """Yield the H3 video VAE's finished frames, one decoded chunk at a time: float32 [1, 3, f, H, W] in 0..1.

    The same loop as `MiniMaxH3VideoVAE.decode_temporal` (comfy/ldm/minimax/vae.py), with the write into a
    whole-clip buffer replaced by a yield, so a caller can encode a part and drop it. `z` is the NORMALISED latent
    [1, 24, T, h, w], as `decode` takes it. The decoder is a ViT with no state between chunks: each chunk is
    tokens [5i, 5i + 7) decoded alone, and the only thing carried is the VAE's own 5-frame overlap, blended here
    by the VAE's own `blend`. So the parts, trimmed to `decode_output_shape`, are bit-identical to `decode`
    (tests/test_decode_stream.py pins that against the installed core). MPI-1857."""
    import torch  # type: ignore

    z = z * model.latents_std.view(1, -1, 1, 1, 1).to(z) + model.latents_mean.view(1, -1, 1, 1, 1).to(z)
    chunk_dec = model.tokens_chunk_size * model.vae_ratio_t
    split_count = int(model.token_drop > 0) + 1
    pad_tokens, num_chunks = model._decode_temporal_chunks(z.shape[2])
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
    dec_overlap = None
    for i in range(num_chunks):
        t0 = i * model.tokens_chunk_size
        clip_dec = model._adaptive_decode(z[:, :, t0:t0 + model.tokens_chunk_size + model.token_overlap])
        for j in range(split_count):
            f0 = j * chunk_dec
            part = clip_dec[:, :, f0:min(f0 + chunk_dec, clip_dec.shape[2]), :, :][:, :, model.frame_pre_padding:, :, :]
            if j == 0:
                if dec_overlap is not None:
                    part = model.blend(dec_overlap, part, model.frame_overlap, dim=-3)
                    dec_overlap = None
                if part.shape[2] > 0:
                    yield model._finalize_pixels(part)
            else:
                dec_overlap = part.contiguous()
        if i == num_chunks - 1 and dec_overlap is not None:
            if dec_overlap.shape[2] > 0:
                yield model._finalize_pixels(dec_overlap)
            dec_overlap = None
        del clip_dec, part


def _streamable_h3(vae):
    """The H3 video VAE's model when `h3_decode_parts` can stand in for its decode, else None."""
    m = getattr(vae, "first_stage_model", None)
    if m is None or not hasattr(m, "_decode_temporal_chunks") or not hasattr(m, "_adaptive_decode"):
        return None
    if getattr(m, "noncausal", False) or not hasattr(m, "decoder"):
        return None
    return m


class MpiDecodeSaveVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT", {"tooltip": "The sampled latent."}),
                "vae": ("VAE", {"tooltip": "The video VAE that decodes it."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01}),
                "filename_prefix": ("STRING", {"default": "MpiVideo"}),
            },
            "optional": {
                "use_audio": ("BOOLEAN", {"default": True, "label_on": "with audio", "label_off": "video only",
                                          "tooltip": "Off = ignore the audio input and encode video-only."}),
                "audio": ("AUDIO",),
                "num_frames": ("INT", {"default": 0, "min": 0, "max": 100000,
                                       "tooltip": "Keep only the first N frames (0 = all). Decoding stops there. Replaces Image Range From Batch after a padded decode."}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000,
                                        "tooltip": "Drop the frames before this one (a lead-in), then keep `num_frames` from here: Image Range From Batch's start_index."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_NODE = True
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = (
        "VAE Decode + Clear Vram + Save Video in one streamed pass. The MiniMax H3 VAE decodes the latent a chunk "
        "at a time and each finished chunk goes straight to the .mp4 encoder, so RAM holds one chunk, not the clip "
        "(Decode + Save held every frame twice as 4-byte floats and bytes: ~56 MB per frame at 2560x1472, the "
        "upscale of an 8 s clip ran a 62 GB Pod out of memory). The frames are the ones VAE Decode returns, bit for "
        "bit; the file is the one Mpi Save Video writes. Any other VAE is decoded whole, then written in chunks. "
        "Frees VRAM when done. Outputs the .mp4's absolute path. `num_frames` cuts the clip (0 = all)."
    )
    FUNCTION = "doit"

    def doit(self, samples, vae, fps, filename_prefix="MpiVideo", use_audio=True, audio=None, num_frames=0, start_frame=0):
        import contextlib
        import threading

        import comfy.model_management as mm  # type: ignore
        import comfy.utils  # type: ignore
        import torch  # type: ignore
        from .vram import _clear_vram

        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("[MpiDecodeSaveVideo] no ffmpeg found (imageio-ffmpeg bundle / VHS_FORCE_FFMPEG_PATH / PATH all failed).")
        latent = samples["samples"]
        if latent.is_nested:
            latent = latent.unbind()[0]

        if hasattr(vae, "throw_exception_if_invalid"):
            vae.throw_exception_if_invalid()
        device_ctx = mm.cuda_device_context(vae.device) if hasattr(mm, "cuda_device_context") else contextlib.nullcontext()
        with device_ctx:
            model = _streamable_h3(vae) if latent.ndim == 5 and latent.shape[0] == 1 and latent.shape[2] > 1 else None
            mm.load_models_gpu([vae.patcher], memory_required=vae.memory_used_decode(latent.shape, vae.vae_dtype),
                               force_full_load=getattr(vae, "disable_offload", False))
            if model is not None:
                _, _, total, h, w = model.decode_output_shape(latent.shape)
                z = latent.to(device=vae.device, dtype=vae.vae_dtype)
                parts = (p[0].permute(1, 2, 3, 0) for p in h3_decode_parts(model, z))  # [1, 3, f, H, W] -> [f, H, W, 3]
            else:
                # No streaming path for this VAE: decode whole (as VAE Decode does), then write in chunks.
                images = vae.decode(latent)
                if images.ndim == 5:
                    images = images.reshape(-1, *images.shape[-3:])
                total, h, w = images.shape[0], images.shape[1], images.shape[2]
                parts = (images[i:i + 8] for i in range(0, total, 8))
            skip = min(max(0, start_frame or 0), total)
            n_out = min(total - skip, num_frames) if num_frames and num_frames > 0 else total - skip

            out_dir = folder_paths.get_output_directory()
            full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, out_dir, w, h)
            name = f"{filename}_{counter:05}.mp4"
            out_path = os.path.join(full_output_folder, name)

            wav_path = None
            proc = None
            ok = False
            try:
                if use_audio and _audio_has_samples(audio):
                    wav_path = tempfile.mktemp(suffix=".wav")
                    _write_wav(audio["waveform"], audio["sample_rate"], wav_path)
                cmd = _save_video_cmd(ffmpeg, w, h, fps, out_path, wav_path=wav_path, n_frames=n_out)
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
                stderr_chunks = []
                drain = threading.Thread(target=lambda: stderr_chunks.append(proc.stderr.read()), daemon=True)
                drain.start()
                bar = comfy.utils.ProgressBar(n_out)
                written = 0
                try:
                    for part in parts:
                        mm.throw_exception_if_processing_interrupted()
                        if skip:
                            dropped = min(skip, part.shape[0])
                            part, skip = part[dropped:], skip - dropped
                            if part.shape[0] == 0:
                                continue
                        part = part[: n_out - written, ..., :3]
                        data = part.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().contiguous().numpy()
                        proc.stdin.write(data.tobytes())
                        written += data.shape[0]
                        bar.update(data.shape[0])
                        if written >= n_out:
                            break
                    proc.stdin.close()
                except BrokenPipeError:
                    pass  # ffmpeg died early; its stderr below has the real reason
                finally:
                    parts = None
                rc = proc.wait()
                drain.join()
                if rc != 0:
                    tail = (stderr_chunks[0] if stderr_chunks else b"").decode("utf-8", "replace")[-2000:]
                    raise RuntimeError(f"[MpiDecodeSaveVideo] ffmpeg failed:\n{tail}")
                if written != n_out:
                    raise RuntimeError(f"[MpiDecodeSaveVideo] decoded {written} frames, expected {n_out}.")
                ok = True
            finally:
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if wav_path and os.path.exists(wav_path):
                    os.remove(wav_path)
                if not ok and os.path.exists(out_path):
                    os.remove(out_path)  # a stopped or failed run leaves no half file

        _clear_vram()
        return {
            "ui": {"videos": [{"filename": name, "subfolder": subfolder, "type": "output", "format": "video/mp4"}]},
            "result": (out_path,),
        }


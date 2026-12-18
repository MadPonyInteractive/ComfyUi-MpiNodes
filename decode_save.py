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


def tiled_decode_stream(vae, latent, tile_size, overlap, temporal_size, temporal_overlap):
    """`vae.decode_tiled`'s frames for a one-clip video latent, handed out a few at a time, or None.

    Returns `([frames, H, W], parts, tile_shape)`: `parts` yields float32 [f, H, W, C] in 0..1 in time order.
    The same maths as core's `decode_tiled` -> `decode_tiled_3d` -> `comfy.utils.tiled_scale_multidim` (arguments
    converted the way the VAE Decode (Tiled) node does it): every window and every spatial tile is decoded in the
    same order, feathered and added into the same accumulator, so the frames are core's, bit for bit (and the
    decoder draws its noise in the same order). The difference is the accumulator: core allocates the whole clip
    (45 MB per frame at 2560x1472, twice with its weights) and returns it; here only the current window and the
    overlap it shares with the next one are held, and a frame is handed out as soon as no later window touches it.
    RAM holds one window (tile_t latent frames, 121 pixel frames for LTX at the node's default), not the clip.
    `tile_shape` is the latent clamped to one tile, for the VRAM estimate. MPI-1857.

    None when this VAE does not go through core's 3-D tiled path (it owns its tiling, is not video, or the latent
    holds more than one clip): the caller then decodes whole."""
    if (latent.ndim != 5 or latent.shape[0] != 1 or getattr(vae, "latent_dim", 0) != 3
            or getattr(vae, "handles_tiling", True) or getattr(vae, "extra_1d_channel", None) is not None
            or not hasattr(vae, "temporal_compression_decode") or not hasattr(vae, "spacial_compression_decode")):
        return None
    # --- the VAE Decode (Tiled) node's conversion, then decode_tiled's, verbatim
    if tile_size < overlap * 4:
        overlap = tile_size // 4
    if temporal_size < temporal_overlap * 2:
        temporal_overlap = temporal_overlap // 2
    temporal_compression = vae.temporal_compression_decode()
    if temporal_compression is not None:
        temporal_size = max(2, temporal_size // temporal_compression)
        temporal_overlap = max(1, min(temporal_size // 2, temporal_overlap // temporal_compression))
    else:
        temporal_size = None
        temporal_overlap = None
    compression = vae.spacial_compression_decode()
    tile_x = tile_y = tile_size // compression
    ov = overlap // compression
    ov_t = 1 if temporal_overlap is None else max(1, temporal_overlap)
    tile = (max(2, temporal_size) if temporal_size is not None else 999, tile_x, tile_y)
    ovl = (ov_t, ov, ov)

    dims = 3
    scale = list(vae.upscale_ratio) if isinstance(vae.upscale_ratio, (tuple, list)) else [vae.upscale_ratio] * dims
    index = vae.upscale_index_formula
    if index is None:
        index = scale
    elif not isinstance(index, (tuple, list)):
        index = [index] * dims

    def get_scale(d, v):
        return scale[d](v) if callable(scale[d]) else scale[d] * v

    def get_pos(d, v):
        return index[d](v) if callable(index[d]) else index[d] * v

    s = latent
    shape = [int(s.shape[d + 2]) for d in range(dims)]
    out_shape = [round(get_scale(d, shape[d])) for d in range(dims)]
    tile_shape = vae._tile_bounded_shape(tuple(latent.shape), tile_x, tile_y, temporal_size)

    def parts():
        import itertools

        import comfy.model_management as mm  # type: ignore
        import torch  # type: ignore

        out_dev = vae.output_device
        channels = vae.output_channels

        def decode_fn(a):
            return vae.first_stage_model.decode(a.to(vae.vae_dtype).to(vae.device)).to(dtype=vae.vae_output_dtype())

        def finish(acc, div, n):
            # core: out.div_(out_div), then decode_tiled's process_output and movedim(1, -1). All element-wise, so
            # doing it eight frames at a time gives the same bytes and keeps the temporaries small.
            for i in range(0, n, 8):
                head = acc[:, :, i:min(i + 8, n)]
                head.div_(div[:, :, i:min(i + 8, n)])
                # process_output is in place by default, so this is a view of the accumulator: copy it out, the
                # accumulator is reused for the next window
                yield vae.process_output(head).movedim(1, -1)[0].clone(memory_format=torch.contiguous_format)

        if all(shape[d] <= tile[d] for d in range(dims)):
            ps = decode_fn(s).to(out_dev)  # the whole latent fits one tile: core writes it straight out
            yield vae.process_output(ps).movedim(1, -1)[0]
            return
        positions = [range(0, shape[d] - ovl[d], tile[d] - ovl[d]) if shape[d] > tile[d] else [0] for d in range(dims)]
        acc = div = None
        have = 0  # frames of the accumulator in use; the rows after them are always zero
        base = 0  # the pixel frame the accumulator starts at
        window = None
        # ONE accumulator for the whole run, sized for the longest window: allocating a fresh one per window held
        # the old and the new together for a moment (11 GB peak where one window is 7 GB at 1080p).
        rows_max = min(out_shape[0], round(get_scale(0, tile[0])))
        for it in itertools.product(*positions):
            s_in = s
            upscaled = []
            for d in range(dims):
                p = max(0, min(shape[d] - ovl[d], it[d]))
                s_in = s_in.narrow(d + 2, p, min(tile[d], shape[d] - p))
                upscaled.append(round(get_pos(d, p)))
            mm.throw_exception_if_processing_interrupted()
            if window != it[0]:
                if have > 0:
                    # a new window: no later window reaches below its start, so those frames are final
                    n = min(max(0, upscaled[0] - base), have)
                    yield from finish(acc, div, n)
                    keep = have - n  # the overlap the next window adds to: move it to the front
                    if keep > 0:
                        tail_acc, tail_div = acc[:, :, n:have].clone(), div[:, :, n:have].clone()
                        acc[:, :, :keep] = tail_acc
                        div[:, :, :keep] = tail_div
                        del tail_acc, tail_div
                    acc[:, :, keep:have].zero_()
                    div[:, :, keep:have].zero_()
                    base += n
                    have = keep
                if have == 0:
                    base = upscaled[0]
            ps = decode_fn(s_in).to(out_dev)
            if window != it[0]:
                window = it[0]
                have = max(have, min(ps.shape[2], out_shape[0] - upscaled[0]))
                if acc is None:
                    rows = max(rows_max, have)
                    acc = torch.zeros([1, channels, rows] + out_shape[1:], device=out_dev)
                    div = torch.zeros([1, 1, rows] + out_shape[1:], device=out_dev)
            mask = torch.ones([1, 1] + list(ps.shape[2:]), device=out_dev)
            for d in range(2, dims + 2):
                feather = round(get_scale(d - 2, ovl[d - 2]))
                if feather >= mask.shape[d]:
                    continue
                for t in range(feather):
                    a = (t + 1) / feather
                    mask.narrow(d, t, 1).mul_(a)
                    mask.narrow(d, mask.shape[d] - 1 - t, 1).mul_(a)
            o, o_d, ps_view, mask_view = acc, div, ps, mask
            for d in range(dims):
                start = upscaled[d] - (base if d == 0 else 0)
                l = min(ps_view.shape[d + 2], out_shape[d] - upscaled[d])
                o = o.narrow(d + 2, start, l)
                o_d = o_d.narrow(d + 2, start, l)
                if l < ps_view.shape[d + 2]:
                    ps_view = ps_view.narrow(d + 2, 0, l)
                    mask_view = mask_view.narrow(d + 2, 0, l)
            o.add_(ps_view * mask_view)
            o_d.add_(mask_view)
            del ps, mask, ps_view, mask_view, o, o_d
        if have > 0:
            yield from finish(acc, div, have)

    return out_shape, parts(), tile_shape


def resize_part_u8(data, width, height):
    """Frames `data` (uint8 [f, H, W, 3] numpy) scaled to `width` x `height` with Lanczos, the filter ImageScale
    "lanczos" uses (PIL, per frame). One streamed part at a time, so RAM holds a part, never the clip.
    Cubric Studio MPI-2010: the Upscale Flow's H3 arm renders Steppe's fixed 2x and lands on the picked size here."""
    import numpy as np
    from PIL import Image

    return np.stack([np.asarray(Image.fromarray(f).resize((width, height), resample=Image.Resampling.LANCZOS))
                     for f in data])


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
                "tile_size": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32,
                                      "tooltip": "0 = off. Above 0: decode in tiles like VAE Decode (Tiled) (same four settings, same frames) but hand out each finished window instead of holding the clip. For LTX-style video VAEs; the MiniMax H3 VAE streams on its own."}),
                "tile_overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32}),
                "temporal_size": ("INT", {"default": 64, "min": 8, "max": 4096, "step": 4,
                                          "tooltip": "Frames decoded at a time. This is also what RAM holds: one window."}),
                "temporal_overlap": ("INT", {"default": 8, "min": 4, "max": 4096, "step": 4}),
                "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 2,
                                  "tooltip": "0 = keep. With height above 0: each decoded part is scaled to width x height (Lanczos) before it is written."}),
                "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 2,
                                   "tooltip": "0 = keep. Both width and height must be above 0 to resize."}),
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
        "Frees VRAM when done. Outputs the .mp4's absolute path. `num_frames` cuts the clip (0 = all). "
        "`width` + `height` above 0 scale each part to that size (Lanczos) before it is written."
    )
    FUNCTION = "doit"

    def doit(self, samples, vae, fps, filename_prefix="MpiVideo", use_audio=True, audio=None, num_frames=0, start_frame=0,
             tile_size=0, tile_overlap=64, temporal_size=64, temporal_overlap=8, width=0, height=0):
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
            tiled = None
            if model is None and tile_size and tile_size > 0:
                tiled = tiled_decode_stream(vae, latent, tile_size, tile_overlap, temporal_size, temporal_overlap)
            mm.load_models_gpu([vae.patcher],
                               memory_required=vae.memory_used_decode(tiled[2] if tiled is not None else latent.shape, vae.vae_dtype),
                               force_full_load=getattr(vae, "disable_offload", False))
            if tiled is not None:
                (total, h, w), parts = tiled[0], tiled[1]
            elif model is not None:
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
            resize = bool(width and height and width > 0 and height > 0 and (width, height) != (w, h))
            if resize:
                w, h = int(width), int(height)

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
                        if resize:
                            data = resize_part_u8(data, w, h)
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


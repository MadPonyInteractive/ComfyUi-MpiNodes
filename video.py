import os
import subprocess
import tempfile

import folder_paths  # type: ignore

from .help_funcs import (
    find_ffmpeg,
    video_has_audio_stream,
    resolve_input_file,
    picker_choices,
    picked_names,
    PICKER_STRING_INPUT,
)

VIDEO_EXTS = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".gif")
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus") + VIDEO_EXTS


class MpiHasAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Video file name, relative to ComfyUI's input/ folder (\"clip.mp4 [output]\" reads output/). An absolute path must be inside input/, output/ or temp/.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("has_audio",)
    CATEGORY = "MpiNodes/Utils"
    DESCRIPTION = (
        "Check if a video file contains an audio stream via ffprobe. "
        "Outputs True if an audio track exists, False otherwise. "
        "Reads the file (not an AUDIO object) to avoid false positives from "
        "lazy audio maps. Defaults to False if ffprobe is missing or errors. "
        "Use to gate an audio wire into CreateVideo so video-only clips "
        "don't crash the workflow."
    )
    FUNCTION = "doit"

    def doit(self, video_path: str):
        return (video_has_audio_stream(video_path),)


def _audio_has_samples(audio):
    """True only if `audio` carries a real, non-empty waveform.

    A connected AUDIO wire is not proof of sound: source nodes that expose an
    AUDIO socket but produce nothing hand down a None/zero-length/all-silent
    waveform. Encoding that stalls the video-only path (and drove the
    invert-switch + double-node workaround). Gate on actual samples instead.
    """
    # audio may be None (unconnected), an ExecutionBlocker (dead branch of a
    # router), a plain dict, or VHS's LazyAudioMap (a Mapping, not a dict).
    # Don't gate on isinstance(dict) — just try to read the waveform.
    try:
        wf = audio["waveform"]
        return wf is not None and wf.numel() > 0
    except Exception:
        return False


# AAC rate for an audio track that has to be encoded from a waveform. ffmpeg's default (~128k)
# audibly degraded a clip after a few saves in a row (extend chain -> upscale, MPI-1603); a copy
# needs no rate at all, so this applies only where the sound really is re-encoded.
AUDIO_BITRATE = "320k"


def _write_wav(waveform, sample_rate, path):
    """Write a ComfyUI AUDIO waveform tensor [B, C, samples] to a WAV file.

    Uses soundfile if available, else stdlib `wave` (16-bit PCM). No new
    dependency required — one of these is always around on a ComfyUI engine.
    """
    import torch  # type: ignore

    # Take first batch item -> [channels, samples] -> [samples, channels]
    wf = waveform[0].transpose(0, 1).contiguous().cpu()

    try:
        import soundfile as sf  # type: ignore

        sf.write(path, wf.numpy(), int(sample_rate))
        return
    except Exception:
        pass

    import wave

    pcm = (wf.clamp(-1.0, 1.0) * 32767.0).to(torch.int16).numpy()
    with wave.open(path, "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


def _probe_video_meta(ffmpeg, path):
    """Read width, height and average fps from ffmpeg's stderr stream dump.

    `ffmpeg -i <file>` with no output exits non-zero but prints the stream
    layout to stderr — we parse the Video line from that. No ffprobe needed
    (portable ComfyUI doesn't ship it). Returns (w, h, fps); fps falls back to
    24.0 if unparseable.
    """
    import re

    proc = subprocess.run([ffmpeg, "-i", path], capture_output=True)
    err = proc.stderr.decode("utf-8", "replace")

    w = h = 0
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", err)
    if m:
        w, h = int(m.group(1)), int(m.group(2))

    fps = 24.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*fps", err)
    if m:
        fps = float(m.group(1))

    return w, h, fps


def _decode_cmd(ffmpeg, path, force_rate=0.0, size=None):
    """The rawvideo decode command, with force_rate resampling inside the single
    pass we already make.

    The `fps` FILTER, not the output `-r`. Both drop/duplicate, but -r converts to
    CFR by rounding each frame's timestamp and overshoots: measured on a 49-frame
    30 fps clip (1.633 s), `-r 24` returns 41 frames, which declared as 24 fps plays
    1.708 s -- 4.6% slow, which is the exact speed mismatch force_rate exists to
    remove. `-vf fps=24` returns 39 (1.625 s), duration preserved.

    Accurate swscale for the yuv -> rgb24 step: the default rounding read every video
    1.2 / 1.5 / 1.6 % dark (R/G/B), and a graph that loads a video and saves it again
    (an extend chain, an upscale of an upscale) compounded it: -4.9 / -6.3 / -6.9 % after
    four passes, measured on a MiniMax H3 clip; with these flags +0.3 / +0.1 / +0.5 %.
    """
    cmd = [ffmpeg, "-i", path]
    vf = []
    if force_rate and force_rate > 0:
        vf.append(f"fps={force_rate:g}")
    if size:  # (w, h): a smaller copy, area-averaged (_small_size, MPI-1829)
        vf.append(f"scale={int(size[0])}:{int(size[1])}:flags=area+accurate_rnd+full_chroma_int")
    if vf:
        cmd += ["-vf", ",".join(vf)]
    return cmd + ["-sws_flags", "accurate_rnd+full_chroma_int", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]


def _decode_frames(ffmpeg, path, w, h, force_rate=0.0, size=None):
    """Decode all frames to an IMAGE tensor [N, H, W, 3] in 0..1 via a raw
    rgb24 pipe. One ffmpeg pass, no intermediate files, no preview.

    force_rate > 0 resamples to that frame rate during the same pass - no
    second decode and no interpolation model.

    The pipe is read in uint8 chunks, then each chunk is converted into one
    preallocated float32 tensor and dropped. The old whole-buffer
    astype + divide peaked near 9x the uint8 size; this holds the uint8
    frames (1x) plus the result (4x), and only the pages already written
    count toward the working set (MPI-1517)."""
    import torch  # type: ignore
    import numpy as np  # type: ignore

    if size:  # decoded at this (w, h) instead of the file's
        w, h = int(size[0]), int(size[1])
    frame_bytes = w * h * 3
    chunk_frames = 8
    chunks = []
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(_decode_cmd(ffmpeg, path, force_rate, size), stdout=subprocess.PIPE, stderr=err)
        eof = False
        while not eof:
            buf = bytearray(frame_bytes * chunk_frames)
            view, got = memoryview(buf), 0
            while got < len(buf):
                r = proc.stdout.readinto(view[got:])
                if not r:
                    eof = True
                    break
                got += r
            view.release()
            if got >= frame_bytes:
                chunks.append(buf if got == len(buf) else buf[:got])
        proc.stdout.close()
        n = sum(len(b) // frame_bytes for b in chunks)
        if proc.wait() != 0 or n == 0:
            err.seek(0)
            tail = err.read().decode("utf-8", "replace")[-2000:]
            raise RuntimeError(f"[MpiLoadVideo] ffmpeg decode failed:\n{tail}")

    out = torch.empty((n, h, w, 3), dtype=torch.float32)
    i = 0
    for j, buf in enumerate(chunks):
        k = len(buf) // frame_bytes
        src = np.frombuffer(buf, dtype=np.uint8, count=k * frame_bytes).reshape(k, h, w, 3)  # writable: no torch warning
        out[i : i + k].copy_(torch.from_numpy(src)).div_(255.0)
        i += k
        chunks[j] = buf = src = None
    return out, n


def _small_size(w, h, max_side):
    """(w, h) scaled so the long side is at most max_side, or None when it already is (or max_side is 0)."""
    if not max_side or max(w, h) <= max_side:
        return None
    k = max_side / max(w, h)
    return max(1, round(w * k)), max(1, round(h * k))


def _silent_audio():
    """The loaders' 1-sample silent sentinel: an AUDIO value that means "no sound"."""
    import torch  # type: ignore

    return {"waveform": torch.zeros((1, 1, 1), dtype=torch.float32), "sample_rate": 44100}


def _pad_to_picture(audio, frames, fps):
    """Pad a sound track shorter than the picture with silence up to frames/fps.

    Encoders end AAC on a whole 1024-sample block, so a clip's sound often stops a
    few ms before its last frame (a 174-frame clip at 24 fps carried 319488 samples,
    237 short of 7.25 s). Every frame-indexed audio node assumes the track covers the
    picture: MpiAudioRange clamped the cut silently and the H3 extend splice raised
    "runs 237 samples past the end" (Cubric Studio MPI-1660). Longer sound is left
    alone - frame-indexed cuts already end it at the picture.
    """
    if audio is None or not fps:
        return audio
    import torch  # type: ignore

    wave = audio["waveform"]
    want = round(frames * audio["sample_rate"] / fps)
    if wave.shape[-1] >= want:
        return audio
    pad = torch.zeros((*wave.shape[:-1], want - wave.shape[-1]), dtype=wave.dtype)
    return {"waveform": torch.cat([wave, pad], dim=-1), "sample_rate": audio["sample_rate"]}


def _load_audio(ffmpeg, path):
    """Extract audio as a ComfyUI AUDIO dict, or None if the file has no audio
    track. Decodes to a temp WAV then reads it back."""
    import torch  # type: ignore

    if not video_has_audio_stream(path):
        return None

    wav_path = tempfile.mktemp(suffix=".wav")
    try:
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", path, "-vn", "-acodec", "pcm_s16le", wav_path],
            capture_output=True,
        )
        if proc.returncode != 0 or not os.path.exists(wav_path):
            return None

        import wave

        with wave.open(wav_path, "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        import numpy as np  # type: ignore

        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        pcm = pcm.reshape(-1, ch).transpose(1, 0)  # [channels, samples]
        waveform = torch.from_numpy(pcm).unsqueeze(0)  # [1, channels, samples]
        return {"waveform": waveform, "sample_rate": sr}
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


class MpiLoadVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "string": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Video file path, relative to ComfyUI's input/ folder (an absolute path must be inside input/, output/ or temp/). Named 'string' so it matches MpiString / MpiAnyChecker outputs.",
                    },
                ),
                "block_if_empty": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "ON: empty/missing path blocks downstream execution. OFF: outputs a blank 1x1 image + silent audio so the graph continues.",
                    },
                ),
            },
            "optional": {
                "force_rate": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 240.0,
                        "step": 1.0,
                        "tooltip": "Resample the video to this frame rate while decoding. 0 = keep the source rate. ffmpeg drops/duplicates frames inside the pass that already happens, so it costs nothing and needs no interpolation model. fps, frame_count and duration are all reported at the forced rate.",
                    },
                ),
                "max_side": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 16384,
                        "step": 1,
                        "tooltip": "Decode a smaller copy whose long side is at most this (0 = full size). width and height still report the FILE's size, and path hands the file on, so nodes that need the full-size frames (Mpi Face Track Crop Video / Paste Video) read them from it a few at a time. Detection and tracking on the small copy keep a 4K clip's RAM at the 1080p level (Cubric Studio MPI-1829).",
                    },
                ),
            },
        }

    # `loaded`, then `path`, are appended LAST so saved links keep their slots.
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "INT", "FLOAT", "INT", "INT", "BOOLEAN", "BOOLEAN", "STRING")
    RETURN_NAMES = (
        "images",
        "audio",
        "fps",
        "frame_count",
        "duration",
        "width",
        "height",
        "has_audio",
        "loaded",
        "path",
    )
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = (
        "Fast, no-frills video loader: decodes frames + audio and reports "
        "source info (fps, frame_count, duration, width, height) in one "
        "ffmpeg pass. No in-graph preview and no VHS param surface, so it "
        "loads much faster than Load Video (Path). Also outputs has_audio "
        "(True when the file contains an audio track). Input is named 'string' "
        "to match MpiString / MpiAnyChecker. Empty/missing path blocks downstream "
        "unless block_if_empty is off, in which case it outputs a blank 1x1 image "
        "+ silent audio so the graph continues. loaded is true only when a video "
        "was decoded, and is never blocked, so it can gate other branches. "
        "force_rate resamples the video to "
        "that frame rate during the same decode pass (0 = keep the source rate); "
        "fps, frame_count and duration are then all reported at the forced rate. "
        "max_side decodes a smaller copy (width/height stay the file's); path is the "
        "file's absolute path. "
        "The path must resolve inside ComfyUI's input/, output/ or temp/ folders."
    )
    FUNCTION = "load"

    def _empty(self, block_if_empty):
        from comfy_execution.graph import ExecutionBlocker  # type: ignore
        import torch  # type: ignore

        if block_if_empty:
            b = ExecutionBlocker(None)
            return (b, b, 0.0, 0, 0.0, 0, 0, False, False, b)
        image = torch.zeros((1, 1, 1, 3), dtype=torch.float32)
        return (image, _silent_audio(), 0.0, 0, 0.0, 0, 0, False, False, "")

    def load(self, string, block_if_empty=True, force_rate=0.0, max_side=0):
        path = resolve_input_file(string)
        ffmpeg = find_ffmpeg()
        if not path or not os.path.isfile(path) or not ffmpeg:
            return self._empty(block_if_empty)

        w, h, fps = _probe_video_meta(ffmpeg, path)
        if w == 0 or h == 0:
            return self._empty(block_if_empty)

        rate = float(force_rate or 0.0)
        images, n = _decode_frames(ffmpeg, path, w, h, rate, _small_size(w, h, max_side))
        if rate > 0:
            fps = rate  # report the rate the frames actually came out at
        audio = _pad_to_picture(_load_audio(ffmpeg, path), n, fps)
        duration = n / fps if fps else 0.0
        # A soundless clip still hands down the silent sentinel: a None here is
        # turned into an ExecutionBlocker by MpiUnpacker and silently blocks
        # every node after it (MPI-1571). has_audio stays False.
        return (images, audio or _silent_audio(), fps, n, duration, w, h, audio is not None, True, os.path.abspath(path))


class MpiLoadVideoUpload(MpiLoadVideo):
    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        types["required"] = {
            # Required: the frontend only attaches the upload button to a
            # required combo.
            "video": (
                picker_choices(VIDEO_EXTS),
                {
                    "video_upload": True,
                    "tooltip": "Pick a video, or use the upload button / drag-and-drop; the file is uploaded into ComfyUI's input/ folder. Used when string is empty or does not load; None picks nothing.",
                },
            ),
            "block_if_empty": types["required"]["block_if_empty"],
        }
        max_side = types["optional"].pop("max_side")
        types["optional"]["string"] = PICKER_STRING_INPUT
        types["optional"]["max_side"] = max_side  # last: saved graphs keep `string` in its widget slot
        return types

    SEARCH_ALIASES = ["load video", "upload video", "open video", "video loader"]
    DESCRIPTION = (
        "Mpi Load Video with a file picker and an upload button (the file is "
        "uploaded into ComfyUI's input/ folder, like the built-in Load Video). "
        "`string` (a file name inside input/, with its subfolder) is tried first, "
        "so an app can inject the file there; if it is empty or does not load, "
        "the picked file is used. Nothing is loaded only when both fail (picker "
        "on None). Same outputs as Mpi Load Video, including loaded, which is false "
        "(never blocked) when nothing was decoded."
    )

    @classmethod
    def VALIDATE_INPUTS(cls, video=None):
        # Pasted/subfolder names are not in the combo list; a missing file
        # blocks at run time instead of failing validation.
        return True

    def load(self, video=None, block_if_empty=True, force_rate=0.0, string="", max_side=0):
        # A name that is not a readable video returns fast, so trying the
        # string before the picker costs nothing unless the string loads.
        for name in picked_names(video, string):
            result = super().load(name, block_if_empty, force_rate, max_side)
            if result[8]:  # loaded
                return result
        return self._empty(block_if_empty)


class MpiLoadAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "string": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Audio (or video) file path, relative to ComfyUI's input/ folder (an absolute path must be inside input/, output/ or temp/). Named 'string' so it matches MpiString / MpiAnyChecker outputs.",
                    },
                ),
                "block_if_empty": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "ON: empty/missing/audio-less path blocks downstream execution. OFF: outputs silent audio so the graph continues.",
                    },
                ),
            },
        }

    # `loaded` is appended LAST so saved links keep their slots.
    RETURN_TYPES = ("AUDIO", "BOOLEAN")
    RETURN_NAMES = ("audio", "loaded")
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = (
        "Load audio from a file path into a ComfyUI AUDIO object, like the "
        "built-in Load Audio but driven by a path string (matches MpiString / "
        "MpiAnyChecker). Works on any file ffmpeg can read, including pulling "
        "the audio track out of a video. Empty/missing/audio-less path blocks "
        "downstream unless block_if_empty is off, in which case it outputs "
        "silent audio so the graph continues. loaded is true only when audio "
        "was read, and is never blocked, so it can gate other branches. The "
        "path must resolve inside ComfyUI's input/, output/ or temp/ folders."
    )
    FUNCTION = "load"

    def _empty(self, block_if_empty):
        from comfy_execution.graph import ExecutionBlocker  # type: ignore
        import torch  # type: ignore

        if block_if_empty:
            return (ExecutionBlocker(None), False)
        return ({"waveform": torch.zeros((1, 1, 1), dtype=torch.float32), "sample_rate": 44100}, False)

    def load(self, string, block_if_empty=True):
        path = resolve_input_file(string)
        ffmpeg = find_ffmpeg()
        if not path or not os.path.isfile(path) or not ffmpeg:
            return self._empty(block_if_empty)

        audio = _load_audio(ffmpeg, path)
        if audio is None:
            return self._empty(block_if_empty)
        return (audio, True)


class MpiLoadAudioUpload(MpiLoadAudio):
    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        types["required"] = {
            # Must be REQUIRED and named `audio`: that is what the frontend's
            # upload extension looks for. web/MpiLoadAudioUpload.js adds the
            # player widget it needs, which core adds only to its own nodes.
            "audio": (
                picker_choices(AUDIO_EXTS),
                {
                    "audio_upload": True,
                    "tooltip": "Pick an audio (or video) file, or use the upload button / drag-and-drop; the file is uploaded into ComfyUI's input/ folder. Used when string is empty or does not load; None picks nothing.",
                },
            ),
            "block_if_empty": types["required"]["block_if_empty"],
        }
        types["optional"] = {"string": PICKER_STRING_INPUT}
        return types

    SEARCH_ALIASES = ["load audio", "upload audio", "open audio", "audio loader"]
    DESCRIPTION = (
        "Mpi Load Audio with a file picker, a player and an upload button (the "
        "file is uploaded into ComfyUI's input/ folder, like the built-in Load "
        "Audio). Reads the audio track of video files too. `string` (a file name "
        "inside input/, with its subfolder) is tried first, so an app can inject "
        "the file there; if it is empty or does not load, the picked file is used. "
        "Nothing is loaded only when both fail (picker on None). Outputs audio and "
        "loaded, which is false (never blocked) when no audio was read."
    )

    @classmethod
    def VALIDATE_INPUTS(cls, audio=None):
        return True  # same reason as MpiLoadVideoUpload

    def load(self, audio=None, block_if_empty=True, string=""):
        for name in picked_names(audio, string):
            result = super().load(name, block_if_empty)
            if result[-1]:
                return result
        return self._empty(block_if_empty)


class MpiSaveVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": (
                    "FLOAT",
                    {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01},
                ),
                "filename_prefix": ("STRING", {"default": "MpiVideo"}),
            },
            "optional": {
                "use_audio": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "with audio",
                        "label_off": "video only",
                        "tooltip": "Off = ignore the audio input and encode video-only. Lets you toggle audio with one boolean — wire audio straight in, no if/else router needed.",
                    },
                ),
                "truncate_to_audio": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "cut to audio",
                        "label_off": "keep full video",
                        "tooltip": "On = end the clip when the audio ends (shorter audio trims the video). Off = keep the full video and pad the audio with silence to match.",
                    },
                ),
                "audio": ("AUDIO",),
                "alpha": (
                    "MASK",
                    {
                        "tooltip": "Optional matte (white = keep). Connected = a transparent .webm (VP9 yuva420p) with this matte as soft alpha; RGB is zeroed only where alpha is 0, so alpha-blind players show black there, not the old background. One mask per frame, or one for all; scaled to the frame size. Unconnected = the usual .mp4.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_NODE = True
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = (
        "Fast save-video node with no in-graph preview and optional audio. "
        "Encodes an IMAGE frame batch (+ optional AUDIO) to a single .mp4 in "
        "one libx264 pass, on the engine — much faster than CreateVideo+"
        "SaveVideo, and remote gens transfer only the final mp4, not the raw "
        "frames. Toggle audio with the use_audio boolean (wire audio straight "
        "in, no if/else router). GPU-agnostic (no nvenc). Outputs the absolute "
        "path of the written mp4, so work can be ordered AFTER the file exists "
        "— hang an Mpi Clear Vram End off it and the VRAM clear stops costing "
        "render time. The path also feeds Mpi Has Audio / Mpi Load Video. "
        "Connect the optional alpha MASK for a transparent .webm (VP9 yuva420p) "
        "instead, the matte as soft alpha."
    )
    FUNCTION = "doit"

    def doit(self, images, fps, filename_prefix="MpiVideo", use_audio=True,
             truncate_to_audio=False, audio=None, alpha=None):
        import torch  # type: ignore

        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError(
                "[MpiSaveVideo] no ffmpeg found (imageio-ffmpeg bundle / "
                "VHS_FORCE_FFMPEG_PATH / PATH all failed)."
            )

        h, w = images.shape[1], images.shape[2]
        frames = _frames_uint8(images, torch)
        if alpha is not None:
            frames = _rgba_from_matte(frames, alpha, torch)

        out_dir = folder_paths.get_output_directory()
        full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, out_dir, w, h
        )
        ext = "webm" if alpha is not None else "mp4"
        name = f"{filename}_{counter:05}.{ext}"
        out_path = os.path.join(full_output_folder, name)

        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba" if alpha is not None else "rgb24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        ]

        wav_path = None
        try:
            if use_audio and _audio_has_samples(audio):
                wav_path = tempfile.mktemp(suffix=".wav")
                _write_wav(audio["waveform"], audio["sample_rate"], wav_path)
                a_codec = ["-c:a", "libopus", "-b:a", "160k"] if alpha is not None else ["-c:a", "aac", "-b:a", AUDIO_BITRATE]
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
                    vid_dur = frames.shape[0] / float(fps) if fps else 0.0
                    cmd += ["-af", "apad", "-t", f"{vid_dur:.6f}"]

            if alpha is not None:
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

            # Stream frames to stdin instead of buffering the whole raw video as
            # one bytes blob (.tobytes() doubled a multi-GB clip in RAM). Write
            # frame-by-frame so peak overhead is one frame, not the whole video.
            frame_view = frames.numpy()
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

            # Drain stderr on a thread. Otherwise ffmpeg — chattier once an audio
            # input is added — fills the ~64KB stderr pipe, blocks, stops reading
            # stdin, and we deadlock writing frames (node hangs forever). Reading
            # stderr only after the write loop is the bug; read it concurrently.
            import threading
            stderr_chunks = []
            drain = threading.Thread(
                target=lambda: stderr_chunks.append(proc.stderr.read()), daemon=True
            )
            drain.start()

            try:
                for f in frame_view:
                    proc.stdin.write(f.tobytes())
                proc.stdin.close()
            except BrokenPipeError:
                pass  # ffmpeg died early; its stderr below has the real reason
            rc = proc.wait()
            drain.join()
            stderr = stderr_chunks[0] if stderr_chunks else b""
            if rc != 0:
                tail = stderr.decode("utf-8", "replace")[-2000:]
                raise RuntimeError(f"[MpiSaveVideo] ffmpeg failed:\n{tail}")
        finally:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)

        return {
            "ui": {"videos": [
                {"filename": name, "subfolder": subfolder, "type": "output", "format": f"video/{ext}"}
            ]},
            # Returned as well as shown, so a node can be ordered after the mp4
            # exists. OUTPUT_NODE keeps the preview; "result" is what makes the
            # path reachable downstream.
            "result": (out_path,),
        }


def _frames_uint8(images, torch, chunk=8):
    """IMAGE [N, H, W, C] in 0..1 -> uint8 RGB [N, H, W, 3] on the CPU, `chunk` frames at a time.
    The whole-batch clamp().mul().round() held two float32 copies of the clip at once: +25 GB for 136 frames of
    3780x2160, on top of the clip itself, which ran a Pod out of RAM (Video Detailer, Cubric Studio MPI-1829).
    Same bytes out; the overhead is now `chunk` frames."""
    n, h, w = images.shape[0], images.shape[1], images.shape[2]
    out = torch.empty((n, h, w, 3), dtype=torch.uint8)
    for i in range(0, n, chunk):
        out[i:i + chunk] = images[i:i + chunk, ..., :3].clamp(0.0, 1.0).mul(255.0).round().to("cpu", torch.uint8)
    return out


def _rgba_from_matte(frames, alpha, torch):
    """uint8 RGB frames (N,H,W,3) + a MASK (N|1,h,w) -> uint8 RGBA (N,H,W,4), the matte as soft alpha.

    The matte is scaled to the frame size (bilinear). RGB is zeroed only where alpha
    is 0: alpha-blind decoders (ffmpeg's native vp9, an H.264 proxy) then show black
    there instead of the original background, while a soft edge keeps its real colour
    and gets no dark fringe (the rule routes/videoExtract.js uses in Cubric Studio).
    """
    n, h, w = frames.shape[0], frames.shape[1], frames.shape[2]
    m = alpha if alpha.dim() == 3 else alpha.reshape(-1, alpha.shape[-2], alpha.shape[-1])
    if m.shape[0] not in (1, n):
        raise ValueError(f"[MpiSaveVideo] alpha has {m.shape[0]} masks for {n} frames (need {n} or 1)")
    a = torch.empty((m.shape[0], h, w), dtype=torch.uint8)
    for i in range(0, m.shape[0], 8):  # 8 masks at a time, as _frames_uint8 (MPI-1829)
        c = m[i:i + 8].to("cpu", torch.float32)
        if c.shape[1] != h or c.shape[2] != w:
            c = torch.nn.functional.interpolate(c.unsqueeze(1), size=(h, w), mode="bilinear",
                                                align_corners=False).squeeze(1)
        a[i:i + 8] = c.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    if a.shape[0] == 1 and n > 1:
        a = a.expand(n, h, w)
    rgb = frames * (a > 0).unsqueeze(-1).to(torch.uint8)
    return torch.cat([rgb, a.unsqueeze(-1)], dim=-1).contiguous()


def _frame_sample(frames, fps, rate, total, from_end):
    """A frame index as a sample index; `from_end` counts it back from the LAST SAMPLE.

    Never from a frame count rounded off the track: at 44100 Hz / 24 fps a frame is
    1837.5 samples, so a real soundtrack is almost never a whole number of frames,
    and rounding its length put "from the end" up to half a frame PAST the end (a
    -125 start on a 199.52-frame track resolved to frame 75 of 200 and ran 875
    samples over). Multiplied before dividing, so a whole-sample answer stays exact.
    """
    i = round(frames * rate / fps)
    return total + i if from_end else i


class MpiAudioRange:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The clip's full soundtrack."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01, "tooltip": "Frame rate the start/end indices are counted in. Wire the loader's own fps - a guessed rate slides the audio against the picture instead of failing."}),
                "start": ("INT", {"default": 0, "min": -0xFFFFFFFFFFFFFFFF, "max": 0xFFFFFFFFFFFFFFFF, "tooltip": "Start FRAME (inclusive). Negative counts from the end. Same convention as MpiListRange, so both nodes take the same two numbers."}),
                "end": ("INT", {"default": -1, "min": -0xFFFFFFFFFFFFFFFF, "max": 0xFFFFFFFFFFFFFFFF, "tooltip": "End FRAME (inclusive). -1 is the last frame. Same convention as MpiListRange."}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = (
        "Cut a soundtrack to a FRAME range, using the same inclusive start/end that "
        "MpiListRange takes, so one pair of numbers windows the picture and the sound "
        "together. Exists for windowed work on an audio-video model: cutting the frames "
        "with MpiListRange and leaving the audio whole hands the model a soundtrack that "
        "does not line up with the picture, and nothing downstream can notice - the "
        "tensors are all valid, the result is just conditioned on the wrong moment."
    )
    FUNCTION = "doit"

    def doit(self, audio, fps, start, end):
        waveform = audio["waveform"]
        rate = audio["sample_rate"]
        total = waveform.shape[-1]

        # end is INCLUSIVE, so its boundary is where the frame after it starts: -1
        # lands on the last sample, not on the end of the last WHOLE frame.
        i0 = _frame_sample(start, fps, rate, total, start < 0)
        i1 = _frame_sample(end + 1, fps, rate, total, end < 0)
        i0, i1 = max(0, min(i0, total)), max(0, min(i1, total))
        if i1 <= i0:
            return ({"waveform": waveform[..., :0], "sample_rate": rate},)
        return ({"waveform": waveform[..., i0:i1], "sample_rate": rate},)


class MpiAudioSplice:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The clip's FULL soundtrack - the one MpiAudioRange was cut from."}),
                "patch": ("AUDIO", {"tooltip": "The window to write back in, e.g. the audio output of MpiH3DecodeAV. Resampled to the full track's rate if it does not already match."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01, "tooltip": "Frame rate the start index is counted in. Wire the loader's own fps - a guessed rate slides the patch against the picture instead of failing."}),
                "start": ("INT", {"default": 0, "min": -0xFFFFFFFFFFFFFFFF, "max": 0xFFFFFFFFFFFFFFFF, "tooltip": "Start FRAME (inclusive) the patch lands on. Negative counts from the end. Same convention as MpiListRange and MpiAudioRange, so the number that CUT the window writes it back."}),
                "crossfade": ("INT", {"default": 50, "min": 0, "max": 2000, "tooltip": "Crossfade at each end of the patch, in milliseconds, ramped INSIDE the patch so the rest of the track is untouched. A hard splice clicks, and a click is the one artefact an audio edit cannot hide."}),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = (
        "Write a run of audio back into a longer soundtrack at a FRAME offset - the "
        "inverse of MpiAudioRange, and the sound half of what MpiImageSplice does for "
        "picture. Windowed work on an audio-video model cuts both streams to a window, "
        "generates, and has to splice both back; without this the picture returns "
        "full-length while regenerated audio stays window-length, which reads as a "
        "video whose sound stops early rather than as a wiring mistake. A patch "
        "running past the end of the track raises rather than landing silently short."
    )
    FUNCTION = "doit"

    def doit(self, audio, patch, fps, start, crossfade):
        import torch

        from .h3 import splice_audio

        waveform = audio["waveform"]
        rate = audio["sample_rate"]
        wave_p = patch["waveform"]
        if patch["sample_rate"] != rate:
            import torchaudio

            wave_p = torchaudio.functional.resample(wave_p, patch["sample_rate"], rate)

        total = waveform.shape[-1]
        # Resolved exactly as MpiAudioRange resolves it, so the number that CUT a
        # window writes it back onto the same sample.
        i0 = max(0, min(total, _frame_sample(start, fps, rate, total, start < 0)))
        i1 = i0 + wave_p.shape[-1]
        # Two frame counts rounded to samples separately (plus any resample) can
        # disagree by a sample: 15 frames at 44100/24 is 27562.5 samples. Such a
        # tail is dropped. A genuinely different window is a whole frame (~40 ms)
        # or more out, far past 1 ms, and still raises.
        if i1 - total > rate // 1000:
            raise ValueError(
                f"A {wave_p.shape[-1]}-sample patch placed at sample {i0} (start "
                f"{start}) runs {i1 - total} samples past the end of a {total}-sample "
                "track. Either start names a different window than the patch came "
                "from, or the patch came from a different clip."
            )
        wave_p = wave_p[..., :total - i0]
        i1 = min(i1, total)

        # splice_audio indexes both tensors in the SAME coordinates, so the patch is
        # laid into a full-length buffer rather than the offset being threaded
        # through it -- one allocation, and the crossfade stays the tested one.
        if wave_p.shape[1] == 1 and waveform.shape[1] > 1:
            wave_p = wave_p.expand(-1, waveform.shape[1], -1)
        placed = torch.zeros_like(waveform[:1])
        placed[..., i0:i1] = wave_p[:1].to(placed)
        spliced = splice_audio(
            waveform[:1], placed, i0, i1, int(rate * crossfade / 1000))
        return ({"waveform": spliced, "sample_rate": rate},)

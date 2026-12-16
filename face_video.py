"""Face Track Crop / Paste that read the full-size frames from the video FILE, a few at a time (Cubric Studio MPI-1829).

The Video Detailer held a 4K clip whole, several times over: the frames (12.4 GB for 136 frames of 3780x2160 as
float32), SAM3's and the region track's full-size masks, the pasted copy, and the save's conversion. ComfyUI keeps
every node's output until the prompt ends, so all of it sat in RAM through the sampler and the VAE and ran a Pod out
of memory. Now detection and tracking run on a smaller copy (Mpi Load Video max_side), Crop Video places each square
in the full frame's pixels and cuts it from the file, and Paste Video decodes, pastes and encodes chunk by chunk
(VideoStream), the way the app's masks work at a capped size and only the final stitch touches the full picture.
"""
import subprocess

import numpy as np
import torch

from .lipsync import FACE_CROP, MpiFaceTrackCrop, MpiFaceTrackPaste, Paster
from .video import _decode_cmd
from .video_stream import VideoStream, probe

_CHUNK = 8
_FORCE_RATE = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0, "step": 0.01, "tooltip": "The frame rate Mpi Load Video re-timed the clip to (its force_rate), so frame i here is its frame i. 0 = the file's own rate."})


def iter_frames(tag, path, chunk=_CHUNK, force_rate=0.0):
    """The file's frames as float32 [k, H, W, 3] chunks in 0..1, in order (the loaders' decode, re-timed to
    force_rate when > 0, as Mpi Load Video's force_rate). Closing the generator early kills ffmpeg."""
    ffmpeg, w, h, _ = probe(tag, path)
    frame_bytes = w * h * 3
    proc = subprocess.Popen(_decode_cmd(ffmpeg, path, force_rate), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            buf = proc.stdout.read(frame_bytes * chunk)
            k = len(buf) // frame_bytes
            if k == 0:
                return
            yield torch.from_numpy(np.frombuffer(buf[:k * frame_bytes], dtype=np.uint8).reshape(k, h, w, 3).copy()
                                   ).to(torch.float32).div_(255.0)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


class _FrameAt:
    """frame(i) -> [1, H, W, 3] from the file, read forward (the colour match asks for a few early frames)."""

    def __init__(self, tag, path, force_rate=0.0):
        self.tag, self.path, self.force_rate, self.it = tag, path, force_rate, None

    def __call__(self, i):
        if self.it is None or i < self.start:
            self.close()
            self.it, self.buf, self.start, self.end = (iter_frames(self.tag, self.path, force_rate=self.force_rate),
                                                       None, 0, 0)
        while self.buf is None or i >= self.end:
            self.buf = next(self.it)
            self.start, self.end = self.end, self.end + self.buf.shape[0]
        return self.buf[i - self.start][None]

    def close(self):
        if self.it is not None:
            self.it.close()
            self.it = None


def _size_of(tag, path):
    _, w, h, _ = probe(tag, path)
    return w, h


class MpiFaceTrackCropVideo(MpiFaceTrackCrop):
    @classmethod
    def INPUT_TYPES(cls):
        t = MpiFaceTrackCrop.INPUT_TYPES()
        req = {"video": ("STRING", {"forceInput": True, "tooltip": "The video file (Mpi Load Video's path). The crops are cut from its full-size frames, read a few at a time."})}
        req.update({k: v for k, v in t["required"].items() if k != "images"})
        req["face_mask"] = ("MASK", {"tooltip": "One tracked face (or region square) per frame, at any size: a smaller copy of the clip is scaled up to the file's frames."})
        opt = dict(t["optional"])
        opt["force_rate"] = _FORCE_RATE
        return {"required": req, "optional": opt}

    DESCRIPTION = (
        "Mpi Face Track Crop that reads the full-size frames from the video file a few at a time, so the clip is never "
        "held whole: the masks may come from a smaller copy (Mpi Load Video max_side) and the squares are placed in "
        "the file's own pixels. Same outputs; pair with Mpi Face Track Paste Video. force_rate: the loader's, when "
        "it re-timed the clip."
    )

    def doit(self, video, face_mask, size, zoom, scale, top_cut, hard_cut, mouth_mask=None, mouth_track=None,
             face_track=None, force_rate=0.0, ear_track=None):
        tag = "MpiFaceTrackCropVideo"
        return super().doit(None, face_mask, size, zoom, scale, top_cut, hard_cut, mouth_mask, mouth_track,
                            frames=iter_frames(tag, video, force_rate=force_rate), src_size=_size_of(tag, video),
                            face_track=face_track, ear_track=ear_track)


class MpiFaceTrackPasteVideo:
    @classmethod
    def INPUT_TYPES(cls):
        t = MpiFaceTrackPaste.INPUT_TYPES()
        req = {"video": ("STRING", {"forceInput": True, "tooltip": "The video file the crops were cut from (Mpi Load Video's path)."})}
        req.update({k: v for k, v in t["required"].items() if k != "images"})
        opt = dict(t["optional"])
        opt["filename_prefix"] = ("STRING", {"default": "MpiVideo"})
        opt["force_rate"] = _FORCE_RATE
        opt["audio"] = ("AUDIO", {"tooltip": "This sound goes on the result instead of the source's, padded with silence or cut to the picture (Lip Sync's new voice). Not connected = the source's sound is copied back."})
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_NODE = True
    CATEGORY = "MpiNodes/ImgOps"
    DESCRIPTION = (
        "Mpi Face Track Paste + Mpi Save Video in one pass that never holds the clip: decodes the video file a few "
        "frames at a time, pastes the re-rendered crops (same options as Mpi Face Track Paste), and encodes the .mp4 "
        "with the source's sound copied back, or the audio input's. Frames past the shortest of video / crops / masks "
        "are dropped, as the paste does. force_rate: the loader's, when it re-timed the clip (the result is saved at "
        "that rate)."
    )
    FUNCTION = "doit"

    def doit(self, video, generated, mask, crop_info, color_match=True, keep_light=False, lock=False, feather_div=80,
             filename_prefix="MpiVideo", force_rate=0.0, audio=None):
        tag = "MpiFaceTrackPasteVideo"
        _, w, h, fps = probe(tag, video)
        if (crop_info["src_w"], crop_info["src_h"]) != (w, h):
            raise ValueError(f"[{tag}] the crops were cut from a {crop_info['src_w']}x{crop_info['src_h']} video, "
                             f"this one is {w}x{h}")
        rate = float(force_rate or 0.0)
        at = _FrameAt(tag, video, rate)
        try:
            p = Paster(generated, mask, crop_info, int(crop_info["frames"]), color_match, keep_light, lock,
                       feather_div, at)
        finally:
            at.close()
        with VideoStream(tag, video, w, h, rate if rate > 0 else fps, filename_prefix, force_rate=rate,
                         audio=audio) as vs:
            i = 0
            while (chunk := vs.read(_CHUNK)) is not None:
                if i >= p.n:
                    continue  # drain the decoder: the clip ends at the shortest
                keep = chunk[:p.n - i]
                hwc = keep.permute(0, 2, 3, 1)  # a view: the paste writes through to `keep`
                for j in range(hwc.shape[0]):
                    p.paste(i + j, hwc[j])
                vs.write(keep)
                i += keep.shape[0]
            return vs.finish()

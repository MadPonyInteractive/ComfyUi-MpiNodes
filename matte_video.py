"""Mpi Save Video Matte: a transparent .webm at the SOURCE's size from a small matte, the clip read from the file
a few frames at a time (Cubric Studio MPI-2000).

The Video cut-out Flow renders its matte at ~1088 at most but ships it as the source's alpha at the source's size.
Through Mpi Save Video that meant the loader's full-size frames (float32, 12.4 GB for 136 frames of 4K), their
uint8 copy and a full-size RGBA copy, all held until the prompt ends. Here the loader decodes a small copy (Mpi Load
Video max_side) and this node reads the full-size frames from the file, scales each chunk's matte up and encodes it
(VideoStream), so RAM is a few frames of the source plus the small matte, whatever the clip's size. Same pixels as
Mpi Save Video's alpha output: the matte is scaled per chunk by the same `_rgba_from_matte`.
"""
from .video import _rgba_from_matte
from .video_stream import VideoStream, probe

import torch

_CHUNK = 8


class MpiSaveVideoMatte:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("STRING", {"forceInput": True, "tooltip": "The video file (Mpi Load Video's path). Its full-size frames are read a few at a time."}),
                "alpha": ("MASK", {"tooltip": "The matte (white = keep), at any size: scaled to the file's frames chunk by chunk. One mask per frame, or one for all."}),
                "filename_prefix": ("STRING", {"default": "MpiVideo"}),
            },
            "optional": {
                "force_rate": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0, "step": 0.01, "tooltip": "The frame rate Mpi Load Video re-timed the clip to (its force_rate), so frame i here is its frame i. 0 = the file's own rate."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    OUTPUT_NODE = True
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = (
        "Mpi Save Video's alpha output that never holds the clip: reads the video file a few frames at a time, "
        "scales the matte (any size, e.g. a render-size one) to each chunk and encodes a transparent .webm "
        "(VP9 yuva420p) at the file's size, RGB zeroed only where alpha is 0, with the source's sound as Opus. "
        "Pair with Mpi Load Video max_side so no node holds full-size frames. force_rate: the loader's, when it "
        "re-timed the clip."
    )
    FUNCTION = "doit"

    def doit(self, video, alpha, filename_prefix="MpiVideo", force_rate=0.0):
        tag = "MpiSaveVideoMatte"
        _, w, h, fps = probe(tag, video)
        m = alpha if alpha.dim() == 3 else alpha.reshape(-1, alpha.shape[-2], alpha.shape[-1])
        rate = float(force_rate or 0.0)
        read = 0
        with VideoStream(tag, video, w, h, rate if rate > 0 else fps, filename_prefix, force_rate=rate,
                         alpha=True) as vs:
            # uint8 straight from the decoder: a float round trip is the same bytes and ~2.4 GB more per 4K chunk.
            while (u8 := vs.read_u8(_CHUNK)) is not None:
                k = u8.shape[0]
                if m.shape[0] == 1 or read + k <= m.shape[0]:
                    vs.write_u8(_rgba_from_matte(u8, m if m.shape[0] == 1 else m[read:read + k], torch))
                read += k
            if m.shape[0] not in (1, read):
                raise ValueError(f"[{tag}] alpha has {m.shape[0]} masks for {read} frames (need {read} or 1)")
            return vs.finish()

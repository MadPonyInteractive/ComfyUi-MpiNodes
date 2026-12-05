"""MpiRepairCadence: rebuild steady motion in a clip that repeats or drops frames (Cubric Studio MPI-1613).

Screen recordings, video calls and phone clips often hold only 12-14 new pictures a second inside a
30 fps file, each shown 1-4 frames at random, or drop frames outright (a variable-rate phone clip).
Converted to a model's 24 fps they keep the stutter. This node:

  1. reads every frame's own timestamp and its grey difference from the frame before (a small decode),
  2. finds the new pictures and when each really happened (rife/cadence.py: first appearance for a
     stutter, even spacing for a steady rate padded into a bigger file),
  3. makes a frame every 1/fps between the two neighbouring pictures with RIFE 4.7 at that exact
     timestep (a frame that falls on a picture is that picture, untouched),
  4. streams the result to an mp4 with the source's audio, so the clip keeps its length and sync.

Measured against the original 24 fps footage of a screen-recorded clip: half the error of the clip as
recorded; a crossfade doubles fast hands and ffmpeg's minterpolate smears them, RIFE does neither.

Kept out of rife/__init__.py for the same reason as stream.py: it needs the pack's ffmpeg helpers.
"""
import json
import os
import re
import subprocess

import numpy as np
import torch
import comfy.utils  # type: ignore
from comfy.model_management import get_torch_device, soft_empty_cache, throw_exception_if_processing_interrupted  # type: ignore

from ..help_funcs import (
    resolve_input_file,
    picker_choices,
    picked_names,
    PICKER_STRING_INPUT,
)
from ..video import VIDEO_EXTS
from ..video_stream import VideoStream, probe
from .cadence import analyse, cut_gaps, plan_output
from .nodes import CKPT_NAME_VER_DICT, MpiRifeVFI, build_scale_list

PASSTHROUGH = ["-fps_mode", "passthrough"]  # frame i is the file's frame i: no duplicates, no drops
MEASURE_WIDTH = 160
WRITE_CHUNK = 8
_PTS = re.compile(r"pts_time:\s*(-?[\d.]+)")


def measure(ffmpeg, path, width=MEASURE_WIDTH):
    """(steps, times): each frame's mean grey difference from the one before, and its timestamp.

    One small decode with the same frame order as the repair's own decode (passthrough). Times come
    from ffmpeg's showinfo (portable ComfyUI ships no ffprobe)."""
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", path, *PASSTHROUGH, "-vf", f"scale={width}:-2,showinfo",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError("[MpiRepairCadence] measure decode failed:\n"
                           + proc.stderr.decode("utf-8", "replace")[-2000:])
    times = [float(m) for m in _PTS.findall(proc.stderr.decode("utf-8", "replace"))]
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    n = len(times)
    if n == 0 or raw.size % n:
        raise RuntimeError(f"[MpiRepairCadence] read {n} timestamps for {raw.size} bytes of frames")
    g = raw.reshape(n, -1).astype(np.float32)
    steps = np.abs(np.diff(g, axis=0)).mean(axis=1)
    return steps, np.asarray(times)


class MpiRepairCadence:

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "ckpt_name": (list(CKPT_NAME_VER_DICT.keys()), {"default": "rife47.pth"}),
                "video": (
                    picker_choices(VIDEO_EXTS),
                    {
                        "video_upload": True,
                        "tooltip": "Pick a video, or use the upload button; the file goes into ComfyUI's input/ folder. Used when string is empty or does not load; None picks nothing.",
                    },
                ),
                "fps": ("FLOAT", {"default": 24.0, "min": 0.0, "max": 120.0, "step": 0.001,
                                  "tooltip": "Frame rate of the repaired clip. 0 keeps the file's own rate."}),
                "filename_prefix": ("STRING", {"default": "MpiVideo"}),
            },
            "optional": {
                "string": PICKER_STRING_INPUT,
                "cuts": ("STRING", {"default": "", "tooltip": "Where the clip cuts: the first frame of each new shot, in seconds, comma-separated (Cubric Studio passes its cut finder's times). Nothing is blended across a cut: the old shot holds until the new one starts."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "report")
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "MpiNodes/Video"
    SEARCH_ALIASES = ["repair frame rate", "stutter", "dropped frames", "duplicate frames", "screen recording"]
    DESCRIPTION = (
        "Rebuilds steady motion in a clip that repeats or drops frames (screen recordings, video calls, "
        "phone clips): finds the new pictures and when each really happened, then fills a frame every "
        "1/fps between them with RIFE 4.7 at the exact timestep. Frames that fall on a picture are kept "
        "as they are; length and audio are kept. `cuts` (seconds of each new shot's first frame) keeps "
        "RIFE off a cut: the old shot holds until the new one starts. Streams, so RAM stays flat. `report` is JSON: verdict "
        "(clean / padded / stutter), pictures per second, stutter share."
    )

    @classmethod
    def VALIDATE_INPUTS(cls, video=None):
        return True  # same reason as MpiLoadVideoUpload: injected names are not in the list

    def run(self, ckpt_name, video, fps=24.0, filename_prefix="MpiVideo", string="", cuts=""):
        path = next((p for p in map(resolve_input_file, picked_names(video, string)) if p and os.path.isfile(p)), None)
        if not path:
            raise RuntimeError(f"[MpiRepairCadence] no video to repair (string={string!r}, video={video!r}).")
        ffmpeg, w, h, src_fps = probe("MpiRepairCadence", path)

        steps, times = measure(ffmpeg, path)
        a = analyse(steps, times)
        out_fps = float(fps) if fps and fps > 0 else src_fps
        is_pic = a["new"]
        # No picture is blended across a cut (a RIFE frame there is half one shot, half the next, MPI-1769)
        gaps = cut_gaps(is_pic, times, [float(c) for c in re.findall(r"-?\d+(?:\.\d+)?", cuts or "")])
        plan = plan_output(a["pic_times"], a["duration"], out_fps, cut_gaps=gaps)
        report = {
            "verdict": a["verdict"], "source_fps": round(src_fps, 3), "out_fps": out_fps,
            "frames": int(len(is_pic)), "pictures": int(is_pic.sum()), "real_fps": round(a["real_fps"], 2),
            "stutter_share": round(a["stutter_share"], 3), "out_frames": len(plan),
            "made": sum(1 for _, s in plan if s > 0), "cuts": len(gaps),
        }

        device = get_torch_device()
        model = MpiRifeVFI()._load_model(ckpt_name, "float32", False, device)
        scale_list = build_scale_list(1.0)
        pbar = comfy.utils.ProgressBar(len(plan))

        try:
            with VideoStream("MpiRepairCadence", path, w, h, out_fps, filename_prefix, decode_args=PASSTHROUGH) as vs:
                pics = {}  # picture index -> [1, 3, h, w] float on cpu; only the two in use are kept
                seen = {"frame": -1, "loaded": -1, "eof": False}

                def picture(k):
                    """Picture k, decoding on until it is in (the last one when the file ends first)."""
                    while seen["loaded"] < k and not seen["eof"]:
                        f = vs.read(1)
                        if f is None:
                            seen["eof"] = True
                            break
                        seen["frame"] += 1
                        i = seen["frame"]
                        if i < len(is_pic) and is_pic[i]:
                            seen["loaded"] += 1
                            pics[seen["loaded"]] = f
                    return pics[min(k, seen["loaded"])]

                out = []
                with torch.inference_mode():
                    for k, s in plan:
                        throw_exception_if_processing_interrupted()
                        for old in [j for j in pics if j < k]:
                            del pics[old]
                        if s <= 0:
                            frame = picture(k)
                        else:
                            a0 = picture(k).to(device)
                            a1 = picture(k + 1).to(device)
                            ts = torch.full((1, 1, 1, 1), s, dtype=torch.float32, device=device)
                            # The same positional call as MpiRifeVFI (fast_mode=False -> `training`,
                            # ensemble=True -> `fastmode`), so it renders what the shipped node renders.
                            frame = model(a0, a1, ts, scale_list, False, True).clamp(0, 1)[:, :, :h, :w].cpu()
                        out.append(frame)
                        if len(out) >= WRITE_CHUNK:
                            vs.write(torch.cat(out))
                            out = []
                        pbar.update(1)
                    if out:
                        vs.write(torch.cat(out))
                # Read the decode to its end: the frames after the last picture are its repeats, and
                # left in the pipe they block ffmpeg, which finish() then waits on forever.
                while vs.read(WRITE_CHUNK) is not None:
                    pass
                result = vs.finish()
        finally:
            soft_empty_cache()

        print(f"[MpiNodes/RepairCadence] {json.dumps(report)}")
        return {"ui": result["ui"], "result": (result["result"][0], json.dumps(report))}


NODE_CLASS_MAPPINGS = {
    "MpiRepairCadence": MpiRepairCadence,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MpiRepairCadence": "Mpi Repair Frame Rate",
}

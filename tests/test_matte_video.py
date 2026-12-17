"""CPU check: Mpi Save Video Matte (Cubric Studio MPI-2000) writes the transparent .webm Mpi Save Video's alpha
output writes, from the video FILE read a few frames at a time and a smaller matte:

- per-frame half-size matte and one matte for all frames: decoded RGBA equal to MpiSaveVideo(images, alpha=...)'s;
- every frame out, the source's size and fps, the source's sound kept as Opus, cut to the picture;
- a matte count that is neither 1 nor the frame count is refused.

    G:/ComfyUi/python_embeded/python.exe -s tests/test_matte_video.py

Needs ComfyUI's folder_paths: set COMFYUI_DIR, default G:/ComfyUi/ComfyUI.
"""
import importlib
import os
import re
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
import folder_paths  # noqa: E402

pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
video = importlib.import_module("mpinodes.video")
mv = importlib.import_module("mpinodes.matte_video")
FFMPEG = importlib.import_module("mpinodes.help_funcs").find_ffmpeg()

WORK = tempfile.mkdtemp(prefix="mpi_matte_video_")
folder_paths.set_output_directory(WORK)
W, H, N, FPS = 320, 180, 21, 12  # 21 frames: two full chunks of 8 and a short one

fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def make_clip():
    path = os.path.join(WORK, "src.mp4")
    subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", f"testsrc2=size={W}x{H}:rate={FPS}:duration={N / FPS}",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=5", "-shortest", "-c:a", "aac",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", path], check=True, capture_output=True)
    return path


def decode_rgba(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-c:v", "libvpx-vp9", "-i", path, "-f", "rawvideo",
                          "-pix_fmt", "rgba", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 4)


def streams(path):
    return subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True).stderr.decode("utf-8", "replace")


def soft_matte(n, w, h):
    """A moving soft disc: hard inside, a ramp at the edge, so the scale-up has soft values to keep."""
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    out = []
    for i in range(n):
        d = ((xx - w * (0.3 + 0.02 * i)) ** 2 + (yy - h * 0.5) ** 2).sqrt()
        out.append((1.0 - (d - h * 0.25) / (h * 0.1)).clamp(0, 1))
    return torch.stack(out)


CLIP = make_clip()
IMAGES, n = video._decode_frames(FFMPEG, CLIP, W, H)
check(n == N, f"source decodes {n} frames (want {N})")

# 1. a half-size matte per frame: same pixels as Mpi Save Video's alpha output
small = soft_matte(N, W // 2, H // 2)
old = decode_rgba(video.MpiSaveVideo().doit(IMAGES, float(FPS), "old", use_audio=False, alpha=small)["result"][0])
out = mv.MpiSaveVideoMatte().doit(CLIP, small, "new")
new_path = out["result"][0]
new = decode_rgba(new_path)
check(new_path.endswith(".webm") and out["ui"]["videos"][0]["format"] == "video/webm", "a .webm, format video/webm")
check(new.shape == (N, H, W, 4), f"every frame at the source's size: {new.shape}")
diff = np.abs(new.astype(int) - old.astype(int))
check(diff.max() == 0, f"RGBA equals MpiSaveVideo's alpha output (max diff {diff.max()})")
info = streams(new_path)
check(re.search(r"Video: vp9.*?320x180", info) is not None and f"{FPS} fps" in info, "VP9, 320x180, source fps")
check("Audio: opus" in info, "the source's sound kept as Opus")
dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
secs = int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3))
check(abs(secs - N / FPS) < 0.08, f"sound cut to the picture: {secs:.3f} s vs {N / FPS:.3f} s")

# 2. one matte for every frame
one = soft_matte(1, W // 3, H // 3)
old1 = decode_rgba(video.MpiSaveVideo().doit(IMAGES, float(FPS), "old1", use_audio=False, alpha=one)["result"][0])
new1 = decode_rgba(mv.MpiSaveVideoMatte().doit(CLIP, one, "new1")["result"][0])
check(new1.shape[0] == N and np.abs(new1.astype(int) - old1.astype(int)).max() == 0,
      "one matte for all frames: broadcast, same pixels")

# 3. a wrong matte count is refused
try:
    mv.MpiSaveVideoMatte().doit(CLIP, soft_matte(N - 3, W // 2, H // 2), "bad")
    check(False, "a matte count of N-3 is refused")
except ValueError as e:
    check("masks for" in str(e), f"a matte count of N-3 is refused: {e}")

print("\nFAILED: " + str(len(fails)) if fails else "\nall passed")
sys.exit(1 if fails else 0)

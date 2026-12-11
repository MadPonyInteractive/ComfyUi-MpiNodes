"""CPU checks for face_video.py (Cubric Studio MPI-1829): Mpi Face Track Crop Video / Paste Video read the full-size
frames from the file a few at a time, with the masks from a smaller copy (Mpi Load Video max_side).

- Crop Video at the file's own size = MpiFaceTrackCrop on the whole clip, bit for bit;
- with half-size masks the squares land within a pixel or two and the mask is nearly the same;
- region_track_scaled takes clicks and reports in the clip's pixels;
- Paste Video writes every frame, the source's fps and sound, and the same pixels the whole-clip paste makes (to the
  encoder's noise).

Needs the bench ComfyUI (folder_paths). Run with:

    G:/ComfyUi/python_embeded/python.exe -s tests/test_face_video.py
"""
import importlib
import os
import subprocess
import sys
import tempfile
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "G:/ComfyUi/ComfyUI")
import folder_paths  # noqa: E402

pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
video = importlib.import_module("mpinodes.video")
lips = importlib.import_module("mpinodes.lipsync")
region = importlib.import_module("mpinodes.region")
fv = importlib.import_module("mpinodes.face_video")
FFMPEG = importlib.import_module("mpinodes.help_funcs").find_ffmpeg()

WORK = tempfile.mkdtemp(prefix="mpi_face_video_")
folder_paths.set_output_directory(WORK)
W, H, N, FPS = 640, 360, 13, 12


def make_clip():
    path = os.path.join(WORK, "src.mp4")
    subprocess.run([FFMPEG, "-y", "-f", "lavfi", "-i", f"testsrc2=size={W}x{H}:rate={FPS}:duration={N / FPS}",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-shortest", "-c:a", "aac",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", path], check=True, capture_output=True)
    return path


def disc(w, h, k=1.0):
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    return torch.stack([(((xx - (200 + 6 * i) * k) ** 2 + (yy - 150 * k) ** 2) < (45 * k) ** 2).float()
                        for i in range(N)])


CLIP = make_clip()
IMAGES, _ = video._decode_frames(FFMPEG, CLIP, W, H)


def test_full_size_is_the_whole_clip_crop():
    m = disc(W, H)
    a = lips.track_crop(IMAGES, m, m, 256, True, 1.6, 0.35, False)
    b = fv.MpiFaceTrackCropVideo().doit(CLIP, m, 256, True, 1.6, 0.35, False, m)
    assert all(torch.equal(x, y) for x, y in [(a[0], b[0]), (a[1], b[1]), (a[3], b[3])]) and a[2] == b[2]


def test_half_size_masks_land_the_same_squares():
    full = lips.track_crop(IMAGES, disc(W, H), disc(W, H), 256, True, 1.6, 0.35, False)
    m = disc(W // 2, H // 2, 0.5)
    half = fv.MpiFaceTrackCropVideo().doit(CLIP, m, 256, True, 1.6, 0.35, False, m)
    assert half[2]["src_w"] == W and half[2]["src_h"] == H
    for (ax, ay), (bx, by), sa, sb in zip(full[2]["origins"], half[2]["origins"], full[2]["sides"], half[2]["sides"]):
        assert abs(ax - bx) <= 2 and abs(ay - by) <= 2 and abs(sa - sb) <= 3, (ax, ay, sa, bx, by, sb)
    iou = (full[1] * half[1]).sum() / ((full[1] + half[1]) > 0).sum()
    assert iou > 0.93, iou


def test_region_speaks_the_clips_pixels():
    click = [{"frame": 0, "x": 200, "y": 150}]
    a = region.region_track_scaled(disc(W, H), click, 300, 120, 5, IMAGES, 0, W, H)
    small = video._decode_frames(FFMPEG, CLIP, W, H, 0, (W // 2, H // 2))[0]
    b = region.region_track_scaled(disc(W // 2, H // 2, 0.5), click, 300, 120, 5, small, 0, W, H)
    assert b[0].shape[1:] == (H // 2, W // 2)  # the masks out stay small
    assert abs(a[2]["side"] - b[2]["side"]) <= 2
    for fa, fb in zip(a[2]["frames"], b[2]["frames"]):
        assert fa["how"] == fb["how"] and abs(fa["x"] - fb["x"]) <= 1.5 and abs(fa["y"] - fb["y"]) <= 1.5


def test_paste_video_is_the_whole_clip_paste():
    m = disc(W, H)
    crop, cmask, info, _ = lips.track_crop(IMAGES, m, m, 256, True, 1.6, 0.35, False)
    gen = (crop * 0.8 + 0.1)[:N - 2]  # a render two frames short: the clip ends at the shortest
    for flags in [(True, False, False), (True, True, True)]:
        want = lips.track_paste(IMAGES, gen, cmask, info, *flags, 24)
        res = fv.MpiFaceTrackPasteVideo().doit(CLIP, gen, cmask, info, *flags, 24, "fv")
        path = res["result"][0]
        got, n = video._decode_frames(FFMPEG, path, W, H)
        assert n == N - 2 == want.shape[0]
        assert (got - want).abs().mean() < 0.01, (got - want).abs().mean()
        _, _, fps = video._probe_video_meta(FFMPEG, path)
        assert abs(fps - FPS) < 0.01 and video.video_has_audio_stream(path)


RATE = 6  # a re-time, as Lip Sync loads every clip at 24 fps (MPI-538)
IMAGES_R, N_R = video._decode_frames(FFMPEG, CLIP, W, H, RATE)


def _sound(path):
    """The file's sound as 16 kHz mono int16 samples."""
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return torch.frombuffer(bytearray(raw), dtype=torch.int16).float()


def test_crop_video_follows_the_loaders_force_rate():
    assert N_R < N
    m = disc(W, H)[:N_R]
    a = lips.track_crop(IMAGES_R, m, m, 256, True, 1.6, 0.35, False)
    b = fv.MpiFaceTrackCropVideo().doit(CLIP, m, 256, True, 1.6, 0.35, False, m, force_rate=RATE)
    assert all(torch.equal(x, y) for x, y in [(a[0], b[0]), (a[1], b[1]), (a[3], b[3])]) and a[2] == b[2]


def test_paste_video_force_rate_and_new_voice():
    m = disc(W, H)[:N_R]
    crop, cmask, info, _ = lips.track_crop(IMAGES_R, m, m, 256, True, 1.6, 0.35, False)
    gen = crop * 0.8 + 0.1
    t = torch.arange(int(16000 * 0.3)) / 16000.0
    voice = {"waveform": torch.sin(2 * torch.pi * 1000 * t)[None, None] * 0.5, "sample_rate": 16000}  # 0.3 s, short
    want = lips.track_paste(IMAGES_R, gen, cmask, info, True, False, True, 24)
    path = fv.MpiFaceTrackPasteVideo().doit(CLIP, gen, cmask, info, True, False, True, 24, "fvr", RATE,
                                            voice)["result"][0]
    got, n = video._decode_frames(FFMPEG, path, W, H)
    assert n == N_R and (got - want).abs().mean() < 0.01, (got - want).abs().mean()
    assert abs(video._probe_video_meta(FFMPEG, path)[2] - RATE) < 0.01
    s = _sound(path)
    assert abs(len(s) / 16000 - N_R / RATE) < 0.06, (len(s) / 16000, N_R / RATE)  # padded to the picture
    head = s[:4000]  # the voice, not the source's 440 Hz: ~1000 crossings a second
    crossings = int(((head[:-1] >= 0) != (head[1:] >= 0)).sum()) / 2 / (len(head) / 16000)
    assert 900 < crossings < 1100, crossings
    assert s[int(16000 * 0.4):].abs().max() < 50  # silence after the 0.3 s voice


def test_loader_max_side_keeps_the_files_size():
    out = video.MpiLoadVideo().load(CLIP, False, 0.0, 320)
    assert tuple(out[0].shape[1:3]) == (180, 320) and (out[5], out[6]) == (W, H) and out[8]
    assert os.path.samefile(out[9], CLIP)
    assert video._small_size(W, H, 0) is None and video._small_size(W, H, 640) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)

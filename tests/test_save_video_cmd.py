"""CPU check that MpiSaveVideo's ffmpeg command is the list below, and that decode_save._save_video_cmd (the copy
MpiDecodeSaveVideo encodes with, MPI-1857) builds the same list for the same input, so the two nodes write the same
file. A change to a flag, its order or the audio branch in either one fails here.

    G:/ComfyUi/python_embeded/python.exe tests/test_save_video_cmd.py
"""
import importlib
import os
import sys
import tempfile
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
video = importlib.import_module("mpinodes.video")
ds = importlib.import_module("mpinodes.decode_save")
import folder_paths  # type: ignore  # noqa: E402

OUT = tempfile.mkdtemp(prefix="mpi_savecmd_")
folder_paths.set_output_directory(OUT)
video.find_ffmpeg = lambda: "FFMPEG"
video._write_wav = lambda wf, sr, path: open(path, "wb").close()
video.AUDIO_BITRATE = "320k"


class FakeProc:
    def __init__(self, cmd):
        self.cmd = cmd
        self.stdin = types.SimpleNamespace(write=lambda b: None, close=lambda: None)
        self.stderr = types.SimpleNamespace(read=lambda: b"")

    def wait(self):
        return 0


def capture(**kw):
    seen = []
    video.subprocess.Popen = lambda cmd, **k: (seen.append(cmd), FakeProc(cmd))[1]
    images = torch.zeros(5, 4, 6, 3)
    video.MpiSaveVideo().doit(images, kw.pop("fps", 24.0), "t", **kw)
    cmd = list(seen[0])
    cmd[-1] = os.path.basename(cmd[-1])  # the numbered output name
    return [c if not c.endswith(".wav") else "WAV" for c in cmd]


AUDIO = {"waveform": torch.zeros(1, 2, 4800), "sample_rate": 48000}
video._audio_has_samples = lambda a: a is not None

EXPECT_PLAIN = ["FFMPEG", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "6x4", "-r", "24.0", "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                "-preset", "fast", "-crf", "18", "-movflags", "+faststart", "t_00001.mp4"]
EXPECT_AUDIO = ["FFMPEG", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "6x4", "-r", "24.0", "-i", "-",
                "-i", "WAV", "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "320k",
                "-af", "apad", "-t", "0.208333",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                "-preset", "fast", "-crf", "18", "-movflags", "+faststart", "t_00001.mp4"]
EXPECT_SHORTEST = [c for c in EXPECT_AUDIO]
i = EXPECT_SHORTEST.index("-af")
EXPECT_SHORTEST[i:i + 4] = ["-shortest"]
EXPECT_ALPHA = ["FFMPEG", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "6x4", "-r", "24.0", "-i", "-",
                "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                "-crf", "20", "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4", "t_00001.webm"]


def test_plain():
    assert capture() == EXPECT_PLAIN, capture()


def test_audio_padded_to_the_picture():
    assert capture(audio=AUDIO) == EXPECT_AUDIO, capture(audio=AUDIO)


def test_audio_truncating():
    assert capture(audio=AUDIO, truncate_to_audio=True) == EXPECT_SHORTEST


def test_use_audio_off_ignores_the_track():
    assert capture(audio=AUDIO, use_audio=False) == EXPECT_PLAIN


def test_alpha_webm():
    assert capture(alpha=torch.ones(5, 4, 6)) == EXPECT_ALPHA


def test_the_decode_save_copy_builds_the_same_command():
    base = lambda **k: ds._save_video_cmd("FFMPEG", 6, 4, 24.0, "t_00001.mp4", **k)
    assert base() == EXPECT_PLAIN
    assert base(wav_path="WAV", n_frames=5) == EXPECT_AUDIO
    assert base(wav_path="WAV", n_frames=5, truncate_to_audio=True) == EXPECT_SHORTEST
    alpha = ds._save_video_cmd("FFMPEG", 6, 4, 24.0, "t_00001.webm", rgba=True)
    assert alpha == EXPECT_ALPHA


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

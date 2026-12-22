"""CPU checks for MpiH3EncodeVideoFile (Cubric Studio MPI-2024).

The streamed encode must give the latent Mpi Load Video -> hold the last frame -> Mpi Crop -> `vae.encode` gives, bit
for bit: a source shorter than, equal to and longer than the asked length, with a hard cut inside a clip and off /32.
A random-weight encoder is enough: the loop, the padding and the crop are under test, not the weights.
Needs a ComfyUI checkout for the core VAE (COMFYUI_DIR, default G:/ComfyUi/ComfyUI).

    G:/ComfyUi/python_embeded/python.exe tests/test_encode_stream.py
"""
import contextlib
import importlib
import os
import subprocess
import sys
import tempfile
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
import comfy.options  # type: ignore  # noqa: E402

sys.argv = [sys.argv[0], "--cpu"]
comfy.options.enable_args_parsing()
import comfy.model_management as mm  # type: ignore  # noqa: E402
import folder_paths  # type: ignore  # noqa: E402
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE  # type: ignore  # noqa: E402

es = importlib.import_module("mpinodes.h3_encode_stream")
video = importlib.import_module("mpinodes.video")
from mpinodes.help_funcs import find_ffmpeg  # type: ignore  # noqa: E402

TMP = tempfile.mkdtemp(prefix="mpi_encode_stream_")
folder_paths.set_input_directory(TMP)
mm.load_models_gpu = lambda *a, **k: None
if not hasattr(mm, "cuda_device_context"):
    mm.cuda_device_context = lambda d: contextlib.nullcontext()


class FakeVae:
    """comfy.sd.VAE's encode for this model, on the CPU: the crop is a no-op on /32 sides."""
    device = output_device = torch.device("cpu")
    vae_dtype = torch.float32
    patcher = None
    disable_offload = False

    def __init__(self):
        torch.manual_seed(0)
        self.first_stage_model = MiniMaxH3VideoVAE(num_layers=0, ch=32, num_res_blocks=1).eval()
        for p in self.first_stage_model.parameters():
            torch.nn.init.normal_(p, 0, 0.05)

    process_input = staticmethod(lambda x: x * 2.0 - 1.0)
    vae_output_dtype = staticmethod(lambda: torch.float32)
    memory_used_encode = staticmethod(lambda shape, dtype: 0)

    def encode(self, images):
        return self.first_stage_model.encode(self.process_input(images.movedim(-1, 0).unsqueeze(0)), device=self.device)


class FakeAudioVae:
    audio_sample_rate = 400

    def encode(self, x):
        return x.movedim(-1, 1)[..., ::10].unsqueeze(1)


VAE = FakeVae()


def clip(frames, w=140, h=100, fps=24):
    """Noise, then a hard cut to a test card at frame 20 (inside the second 17-frame clip)."""
    path = os.path.join(TMP, f"c{frames}_{fps}.mp4")
    graph = (f"testsrc2=s={w}x{h}:r={fps},split[a][b];[a]trim=end_frame=20,negate[x];"
             f"[b]trim=start_frame=20:end_frame={frames},setpts=PTS-STARTPTS[y];[x][y]concat=n=2:v=1")
    if frames <= 20:
        graph = f"testsrc2=s={w}x{h}:r={fps},trim=end_frame={frames}"
    subprocess.run([find_ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", graph, "-pix_fmt", "yuv420p", path], check=True)
    return path


def old_path(path, length):
    """The graph this replaces: load everything, hold the last frame, crop to /32, encode."""
    images = video.MpiLoadVideo().load(path, True, 24.0)[0]
    if len(images) < length:
        images = torch.cat([images, images[-1:].repeat(length - len(images), 1, 1, 1)])
    images = images[:length]
    h, w = images.shape[1] // 32 * 32, images.shape[2] // 32 * 32
    y, x = (images.shape[1] - h) // 2, (images.shape[2] - w) // 2
    return VAE.encode(images[:, y:y + h, x:x + w])


def encode(path, length):
    sound = {"waveform": torch.ones(1, 2, 400 * length // 24), "sample_rate": 400}
    (latent,) = es.MpiH3EncodeVideoFile().doit(VAE, FakeAudioVae(), path, sound, length)
    return latent["samples"].tensors


def test_same_latent_as_the_whole_clip():
    for frames, length in ((5, 5), (17, 22), (22, 22), (30, 39), (34, 39), (35, 56), (39, 39), (60, 39), (70, 73)):
        path = clip(frames)
        want = old_path(path, length)
        got, audio = encode(path, length)
        assert got.shape[2] == length // 17 * 5 + 2, (frames, length, got.shape)
        assert torch.equal(got, want), (frames, length, float((got - want).abs().max()))
        assert audio.shape[-1] > 0


def test_the_latent_is_contiguous():
    """The real encoder ends in a permuted layout. `vae.encode` hands out a contiguous copy; the same values in another
    layout round differently in a GPU bilinear upscale, and the finished video changes."""
    model, path = VAE.first_stage_model, clip(39)
    want = old_path(path, 39)
    real = model._adaptive_encode
    model._adaptive_encode = lambda x: real(x).permute(0, 2, 3, 4, 1).contiguous().permute(0, 4, 1, 2, 3)
    try:
        got = encode(path, 39)[0]
    finally:
        del model._adaptive_encode
    assert torch.equal(got, want)
    assert got.is_contiguous(), got.stride()


def test_force_rate_matches_the_loader():
    path = clip(60, fps=30)
    assert torch.equal(encode(path, 56)[0], old_path(path, 56))


def test_a_small_loader_counts_the_same_frames():
    """The graphs read the length from a loader on a small max_side: same count, the file's own size."""
    for path in (clip(70), clip(60, fps=30)):
        full = video.MpiLoadVideo().load(path, True, 24.0)
        small = video.MpiLoadVideo().load(path, True, 24.0, 32)
        assert small[0].shape[1:3] == (23, 32)
        assert full[2:8] == small[2:8] and full[9] == small[9]


def test_refusals():
    for args, err in (((clip(5), 40), ValueError), (("missing.mp4", 39), FileNotFoundError)):
        try:
            encode(*args)
        except err:
            continue
        raise AssertionError(args)


if __name__ == "__main__":
    with torch.inference_mode():
        for name, fn in list(globals().items()):
            if name.startswith("test_"):
                fn()
                print("ok", name)

"""CPU checks for ds.h3_decode_parts and MpiDecodeSaveVideo (Cubric Studio MPI-1857).

The streamed H3 decode must give the frames `MiniMaxH3VideoVAE.decode` gives, bit for bit, at every latent length
(still, pad and tail cases), and the node must write the file MpiSaveVideo writes for those frames. A random-weight
one-layer decoder is enough: the loop, the overlap blend and the trimming are what is under test, not the weights.
Needs a ComfyUI checkout for the core VAE (COMFYUI_DIR, default G:/ComfyUi/ComfyUI) and PyAV for reading the mp4s.

    G:/ComfyUi/python_embeded/python.exe tests/test_decode_stream.py
"""
import importlib
import os
import sys
import tempfile
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
video = importlib.import_module("mpinodes.video")
ds = importlib.import_module("mpinodes.decode_save")
import av  # type: ignore  # noqa: E402
import comfy.model_management as mm  # type: ignore  # noqa: E402
import folder_paths  # type: ignore  # noqa: E402
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE  # type: ignore  # noqa: E402

OUT = tempfile.mkdtemp(prefix="mpi_decode_stream_")
folder_paths.set_output_directory(OUT)
mm.load_models_gpu = lambda *a, **k: None
video_vram = importlib.import_module("mpinodes.vram")
video_vram._clear_vram = lambda: None
if not hasattr(mm, "cuda_device_context"):
    mm.cuda_device_context = lambda d: __import__("contextlib").nullcontext()


def make_model(seed=0):
    torch.manual_seed(seed)
    m = MiniMaxH3VideoVAE(num_layers=1, encoder=False)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)
    return m.eval()


MODEL = make_model()


def latent(t, seed=1, hw=(4, 6)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 24, t, *hw, generator=g)


def streamed(model, z, total=None):
    parts = list(ds.h3_decode_parts(model, z))
    out = torch.cat(parts, dim=2)
    return out if total is None else out[:, :, :total]


@torch.no_grad()
def test_equals_decode_at_every_length():
    for t in (2, 3, 5, 6, 7, 8, 9, 12, 14, 17, 22, 30):
        z = latent(t, seed=t)
        ref = MODEL.decode(z.clone())
        got = streamed(MODEL, z, ref.shape[2])
        assert got.shape == ref.shape, (t, got.shape, ref.shape)
        assert torch.equal(got, ref), t
        assert ref.std() > 0.01, "the check needs frames that differ"  # not a constant clamp


@torch.no_grad()
def test_parts_are_chunks_not_the_clip():
    z = latent(32, seed=3)  # 5k+2 latents = 6 clips of 17 frames, 101 frames
    sizes = [p.shape[2] for p in ds.h3_decode_parts(MODEL, z)]
    assert len(sizes) >= 5 and max(sizes) <= 20, sizes


@torch.no_grad()
def test_stream_reads_the_latent_without_changing_it():
    z = latent(12, seed=5)
    keep = z.clone()
    list(ds.h3_decode_parts(MODEL, z))
    assert torch.equal(z, keep)


class FakeVAE:
    def __init__(self, model):
        self.first_stage_model = model
        self.device = torch.device("cpu")
        self.vae_dtype = torch.float32
        self.patcher = object()
        self.disable_offload = False

    def memory_used_decode(self, shape, dtype):
        return 0

    @torch.no_grad()
    def decode(self, z):
        return self.first_stage_model.decode(z).movedim(1, -1)  # what comfy.sd.VAE.decode returns


class WholeOnlyModel:
    """A VAE with no streaming path: the node must decode it whole and still write the file."""
    def __init__(self, model):
        self.decode = model.decode


def read_frames(path):
    with av.open(path) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def save_ref(images, fps, prefix, audio=None):
    r = video.MpiSaveVideo().doit(images, fps, prefix, audio=audio)
    return r["result"][0]


@torch.no_grad()
def test_file_matches_save_video_of_the_whole_decode():
    z = latent(12, seed=7, hw=(8, 8))  # 128 px, 12 latents -> ~45 frames
    whole = MODEL.decode(z.clone())
    images = whole.movedim(1, -1)[0] if whole.ndim == 5 else whole
    images = whole[0].permute(1, 2, 3, 0).contiguous()
    ref = read_frames(save_ref(images, 24.0, "ref"))
    got_path = ds.MpiDecodeSaveVideo().doit({"samples": z}, FakeVAE(MODEL), 24.0, "got")["result"][0]
    got = read_frames(got_path)
    assert got.shape == ref.shape and np.array_equal(got, ref), (got.shape, ref.shape)


@torch.no_grad()
def test_num_frames_cuts_and_keeps_the_audio_to_the_picture():
    z = latent(12, seed=8, hw=(8, 8))
    audio = {"waveform": torch.zeros(1, 2, 48000 * 3), "sample_rate": 48000}  # 3 s, longer than the cut
    path = ds.MpiDecodeSaveVideo().doit({"samples": z}, FakeVAE(MODEL), 24.0, "cut", audio=audio, num_frames=30)["result"][0]
    with av.open(path) as c:
        v = c.streams.video[0]
        n = sum(1 for _ in c.decode(video=0))
        assert n == 30, n
        assert len(c.streams.audio) == 1
    with av.open(path) as c:
        a = sum(f.samples for f in c.decode(audio=0))
        assert abs(a / c.streams.audio[0].rate - 30 / 24) < 0.05, a


@torch.no_grad()
def test_start_frame_drops_a_lead_in_like_image_range():
    # Video Edit: VAE Decode -> Image Range From Batch (start_index = the lead-in, num_frames) -> Mpi Save Video.
    # 17 frames dropped is more than one decoded chunk, so the skip spans parts (Cubric Studio MPI-1986).
    z = latent(12, seed=11, hw=(8, 8))
    whole = MODEL.decode(z.clone())[0].permute(1, 2, 3, 0).contiguous()
    for start, num in ((17, 20), (17, 0), (3, 5)):
        ref = read_frames(save_ref(whole[start:start + num] if num else whole[start:], 24.0, "lead_ref"))
        got = read_frames(ds.MpiDecodeSaveVideo().doit({"samples": z}, FakeVAE(MODEL), 24.0, "lead",
                                                       start_frame=start, num_frames=num)["result"][0])
        assert got.shape == ref.shape and np.array_equal(got, ref), (start, num, got.shape, ref.shape)


@torch.no_grad()
def test_a_vae_without_a_stream_path_still_writes_the_same_file():
    z = latent(7, seed=9, hw=(8, 8))
    fake = FakeVAE(WholeOnlyModel(MODEL))
    fake.first_stage_model.decode = MODEL.decode
    path = ds.MpiDecodeSaveVideo().doit({"samples": z}, fake, 24.0, "whole")["result"][0]
    ref = read_frames(ds.MpiDecodeSaveVideo().doit({"samples": z}, FakeVAE(MODEL), 24.0, "streamed")["result"][0])
    assert np.array_equal(read_frames(path), ref)


@torch.no_grad()
def test_no_half_file_after_a_failure():
    z = latent(7, seed=10, hw=(8, 8))
    before = set(os.listdir(OUT))

    class Boom(FakeVAE):
        pass

    orig = ds.h3_decode_parts

    def dying(model, z):
        it = orig(model, z)
        yield next(it)
        raise RuntimeError("boom")

    ds.h3_decode_parts = dying
    try:
        ds.MpiDecodeSaveVideo().doit({"samples": z}, Boom(MODEL), 24.0, "dies")
        raise AssertionError("expected a failure")
    except RuntimeError as e:
        assert "boom" in str(e)
    finally:
        ds.h3_decode_parts = orig
    assert not [f for f in set(os.listdir(OUT)) - before if f.startswith("dies")]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

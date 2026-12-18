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


class TiledFakeDecoder:
    """A stand-in LTX-style video decoder: latent [1, 4, T, h, w] -> frames [1, 3, 4T-3, 4h, 4w]. A conv mixes
    neighbouring latents (so a window edge matters), and noise is drawn on every call (like LTX's timestep
    conditioning), so a different call ORDER gives different frames."""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(3, 4, 3, 3, 3, generator=g) * 0.2

    def decode(self, x):
        x = x + 0.05 * torch.randn_like(x)
        y = torch.nn.functional.conv3d(x, self.w, padding=1)
        t, h, w = x.shape[2:]
        return torch.nn.functional.interpolate(y, size=(4 * t - 3, 4 * h, 4 * w), mode="trilinear", align_corners=True)


class TiledFakeVAE(FakeVAE):
    """The attributes core's decode_tiled and tiled_decode_stream read from a comfy.sd.VAE with a 3-D latent."""
    latent_dim = 3
    handles_tiling = False
    extra_1d_channel = None
    output_channels = 3
    upscale_ratio = (lambda a: max(0, a * 4 - 3), 4, 4)
    upscale_index_formula = (4, 4, 4)
    output_device = torch.device("cpu")

    def __init__(self):
        super().__init__(TiledFakeDecoder())

    def temporal_compression_decode(self):
        return 4

    def spacial_compression_decode(self):
        return 4

    def vae_output_dtype(self):
        return torch.float32

    def process_output(self, image):
        # comfy.sd.VAE's default (sd.py): IN PLACE, returns its argument, so a "part" would be a view of the
        # accumulator unless the stream copies it out
        return image.add_(1.0).div_(2.0).clamp_(0.0, 1.0)

    def _tile_bounded_shape(self, shape, tile_x, tile_y, tile_t):
        s = list(shape)
        s[2] = min(s[2], tile_t) if tile_t is not None else s[2]
        s[3] = min(s[3], tile_y)
        s[4] = min(s[4], tile_x)
        return tuple(s)

    def core_decode_tiled(self, latent, tile_size, overlap, temporal_size, temporal_overlap):
        """What VAE Decode (Tiled) -> comfy.sd.VAE.decode_tiled -> decode_tiled_3d returns, run on core's own
        comfy.utils.tiled_scale_multidim."""
        import comfy.utils  # type: ignore
        if tile_size < overlap * 4:
            overlap = tile_size // 4
        if temporal_size < temporal_overlap * 2:
            temporal_overlap = temporal_overlap // 2
        temporal_size = max(2, temporal_size // 4)
        temporal_overlap = max(1, min(temporal_size // 2, temporal_overlap // 4))
        tx = tile_size // 4
        fn = lambda a: self.first_stage_model.decode(a.to(self.vae_dtype).to(self.device)).to(dtype=self.vae_output_dtype())
        out = comfy.utils.tiled_scale_multidim(latent, fn, tile=(max(2, temporal_size), tx, tx),
                                               overlap=(max(1, temporal_overlap), overlap // 4, overlap // 4),
                                               upscale_amount=self.upscale_ratio, out_channels=3,
                                               index_formulas=self.upscale_index_formula, output_device=self.output_device)
        return self.process_output(out).movedim(1, -1)


def tiled_latent(t, hw, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, 4, t, *hw, generator=g)


TILED_ARGS = (32, 8, 32, 8)  # tile_size, overlap, temporal_size, temporal_overlap -> 8-latent tiles, 2-latent overlaps


@torch.inference_mode()  # as a ComfyUI prompt runs: process_output updates the decoded tensor in place
def test_tiled_stream_equals_core_decode_tiled_at_every_length():
    vae = TiledFakeVAE()
    for t, hw in ((2, (5, 5)), (5, (6, 5)), (8, (8, 8)), (9, (8, 8)), (13, (9, 11)), (20, (9, 9)), (33, (6, 14)), (50, (5, 5))):
        z = tiled_latent(t, hw, seed=t)
        torch.manual_seed(1234)
        ref = vae.core_decode_tiled(z, *TILED_ARGS)
        torch.manual_seed(1234)
        shape, parts, _ = ds.tiled_decode_stream(vae, z, *TILED_ARGS)
        got = list(parts)
        assert max(p.shape[0] for p in got) <= max(8, ref.shape[1]) and (len(got) > 1 or t <= 8), (t, [p.shape for p in got])
        got = torch.cat(got, dim=0)
        assert got.shape == ref.shape[1:], (t, got.shape, ref.shape)
        assert list(shape) == [ref.shape[1], ref.shape[2], ref.shape[3]], (t, shape, ref.shape)
        assert torch.equal(got, ref[0]), (t, (got - ref[0]).abs().max())
        assert ref.std() > 0.01


def test_tiled_stream_runs_under_inference_mode_like_a_comfyui_prompt():
    # ComfyUI executes every prompt under torch.inference_mode(): the accumulators are inference tensors there and
    # are updated in place (the real-weights run failed here once outside it).
    vae = TiledFakeVAE()
    with torch.inference_mode():
        z = tiled_latent(20, (9, 9), seed=4)
        torch.manual_seed(9)
        ref = vae.core_decode_tiled(z, *TILED_ARGS)
        torch.manual_seed(9)
        got = torch.cat(list(ds.tiled_decode_stream(vae, z, *TILED_ARGS)[1]), dim=0)
        assert torch.equal(got, ref[0])


@torch.inference_mode()
def test_tiled_stream_hands_out_small_parts_and_holds_one_window():
    vae = TiledFakeVAE()
    z = tiled_latent(50, (5, 5), seed=3)
    sizes = [p.shape[0] for p in ds.tiled_decode_stream(vae, z, *TILED_ARGS)[1]]
    assert max(sizes) <= 8 and sum(sizes) == 4 * 50 - 3 and len(sizes) > 20, sizes


@torch.inference_mode()
def test_tiled_stream_is_none_for_a_vae_that_owns_its_tiling_or_a_batch():
    vae = TiledFakeVAE()
    assert ds.tiled_decode_stream(vae, torch.zeros(2, 4, 9, 6, 6), *TILED_ARGS) is None
    vae.handles_tiling = True
    assert ds.tiled_decode_stream(vae, tiled_latent(9, (6, 6)), *TILED_ARGS) is None


@torch.inference_mode()
def test_node_tiled_file_matches_save_video_of_core_decode_tiled():
    vae = TiledFakeVAE()
    z = tiled_latent(20, (6, 7), seed=21)
    torch.manual_seed(77)
    whole = vae.core_decode_tiled(z, *TILED_ARGS)
    ref = read_frames(save_ref(whole.reshape(-1, *whole.shape[-3:]), 24.0, "tiled_ref"))
    torch.manual_seed(77)
    got_path = ds.MpiDecodeSaveVideo().doit({"samples": z}, vae, 24.0, "tiled_got", tile_size=32, tile_overlap=8,
                                            temporal_size=32, temporal_overlap=8)["result"][0]
    got = read_frames(got_path)
    assert got.shape == ref.shape and np.array_equal(got, ref), (got.shape, ref.shape)
    # and the cut keeps working over the tiled path
    cut = read_frames(ds.MpiDecodeSaveVideo().doit({"samples": z}, vae, 24.0, "tiled_cut", start_frame=5, num_frames=20,
                                                   tile_size=32, tile_overlap=8, temporal_size=32, temporal_overlap=8)["result"][0])
    assert cut.shape[0] == 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

"""LTXVTiledFusionSampler gets one live preview per step (Cubric Studio MPI-1737).

Runs the REAL pinned ComfyUI-LTXVideo sampler loop on CPU: real tile grid (grid_cycle 2, so the
grid moves between steps), real Gaussian blend, real k-diffusion euler, real inpaint mask with a
guide frame appended. Only the model is stubbed: a pointwise linear denoiser D(x) = A*x + B, so
the true denoised picture of every step can be worked out WITHOUT the sampler, from its own
seeded noise. Each preview the hook emits must equal it; the last one must equal the output.
Also: the sampler's `_one_sampler_step` is put back, and a loop without the expected locals
loses its previews with a warning but still samples.

Needs a ComfyUI checkout with ComfyUI-LTXVideo in custom_nodes (CPU is enough). Run with that
ComfyUI's python:

    python tests/test_tiled_fusion_preview.py <ComfyUI dir>
"""
import importlib
import logging
import os
import sys
import types

COMFY = os.path.abspath(sys.argv[1])
TAELTX = sys.argv[2] if len(sys.argv) > 2 else None  # optional: the real LTX tiny decoder
sys.argv = [sys.argv[0], "--cpu"]  # ComfyUI parses argv on import
sys.path.insert(0, COMFY)

import torch  # noqa: E402

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()  # else --cpu is ignored and the sampler picks the GPU

import comfy.model_management  # noqa: E402
import comfy.latent_formats  # noqa: E402
import comfy.sampler_helpers  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.patcher_extension  # noqa: E402


def _package(name, path):
    pkg = types.ModuleType(name)
    pkg.__path__ = [path]
    sys.modules[name] = pkg


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_package("mpinodes", ROOT)
_package("ltxv", os.path.join(COMFY, "custom_nodes", "ComfyUI-LTXVideo"))
assert comfy.model_management.get_torch_device().type == "cpu", "not on CPU"
tfp = importlib.import_module("mpinodes.tiled_fusion_preview")
ltxv = importlib.import_module("ltxv.tiled_fusion_sampler")

A, B = 0.3, 0.1
SIGMAS = torch.tensor([1.0, 0.9, 0.6, 0.3, 0.0])
C, H, W = 4, 16, 16
SEED = 7


class _Sampling:
    def noise_scaling(self, sigma, noise, latent_image, max_denoise=False):
        return sigma * noise + (1.0 - sigma) * latent_image


class _Inner:
    model_sampling = _Sampling()

    def scale_latent_inpaint(self, x, sigma, noise, latent_image, **_):
        return self.model_sampling.noise_scaling(sigma.reshape(-1, 1, 1, 1, 1), noise, latent_image)


class _Diffusion:
    latent_format = comfy.latent_formats.LTXV()
    model_sampling = _Sampling()

    def process_latent_in(self, x):
        return x

    def process_latent_out(self, x):
        return x


class _Model:
    model = _Diffusion()
    load_device = torch.device("cpu")

    def __init__(self):
        self.model_options = {}
        self.wrappers = comfy.patcher_extension.WrappersMP.init_wrappers()

    def clone(self):
        n = _Model()
        n.wrappers = {k: {kk: list(vv) for kk, vv in v.items()} for k, v in self.wrappers.items()}
        return n

    # ComfyUI's own store, not a copy of it.
    add_wrapper_with_key = comfy.model_patcher.ModelPatcher.add_wrapper_with_key
    get_wrappers = comfy.model_patcher.ModelPatcher.get_wrappers

    def pre_run(self):
        pass

    def cleanup(self):
        pass


comfy.sampler_helpers.prepare_sampling = lambda model, shape, conds, opts: (_Inner(), conds, [])
comfy.sampler_helpers.cleanup_models = lambda *a, **k: None
comfy.samplers.process_conds = lambda inner, noise, conds, device, **k: conds
comfy.samplers.sampling_function = lambda inner, x, t, neg, pos, cfg, model_options=None, seed=None: A * x + B


def inputs(frames, guides, overlap, tile_frames, channels=C):
    latent = torch.randn(1, channels, frames + guides, H, W, generator=torch.Generator().manual_seed(1))
    mask = torch.ones(1, 1, frames + guides, H, W)
    mask[:, :, frames:] = 0.0  # appended guide frames: kept, not denoised
    cond = [[torch.zeros(1, 1, 8), {}]]
    return dict(model=_Model(), positive=cond, negative=cond,
                latents={"samples": latent, "noise_mask": mask}, sigmas=SIGMAS,
                sampler=comfy.samplers.ksampler("euler"), seed=SEED, cfg=1.0,
                tile_width=256, tile_height=256, overlap_frac=overlap, blend_var=0.05, grid_cycle=2,
                tile_frames=tile_frames)


def truth(latent, frames):
    """Every step's denoised content, from the sampler's own seeded noise, no sampler involved."""
    noise = torch.randn(latent.shape, generator=torch.Generator(device="cpu").manual_seed(SEED))
    x = (SIGMAS[0] * noise + (1 - SIGMAS[0]) * latent)[:, :, :frames]
    out = []
    for s in range(len(SIGMAS) - 1):
        sig, nxt = float(SIGMAS[s]), float(SIGMAS[s + 1])
        x0 = A * x + B
        out.append(x0)
        x = x + (nxt - sig) * (x - x0) / sig
    return out, x


SHOWN = []  # what the hook emitted; the patch is installed once, so it is cleared per run
tfp.patch(ltxv.LTXVTiledFusionSampler, ltxv,
          make_callback=lambda model, steps: lambda s, x0, x, n: SHOWN.append((s, n, x0.clone())))


def run(label, frames, guides, overlap, tile_frames):
    SHOWN.clear()
    shown = SHOWN
    tiles = []
    step_fn = ltxv._one_sampler_step
    # Count the tiles the loop really steps (the hook sits outside this counter).
    ltxv._one_sampler_step = lambda *a, **k: (tiles.append(1), step_fn(*a, **k))[1]
    try:
        args = inputs(frames, guides, overlap, tile_frames)
        result = ltxv.LTXVTiledFusionSampler().sample(**args)[0]["samples"]
    finally:
        ltxv._one_sampler_step = step_fn
    want, final = truth(args["latents"]["samples"], frames)

    assert [s for s, _, _ in shown] == [0, 1, 2, 3], [s for s, _, _ in shown]
    assert all(n == 4 for _, n, _ in shown)
    assert len(tiles) > len(shown), "one tile per step: this case proves nothing about the blend"
    for (s, _, x0), x0_true in zip(shown, want):
        assert x0.shape == (1, C, frames, H, W), x0.shape
        err = (x0 - x0_true).abs().max().item()
        assert err < 1e-4, f"{label} step {s}: preview is off the true denoised picture by {err}"
    assert (result[:, :, :frames] - final).abs().max().item() < 1e-4, "sampling itself changed"
    assert (shown[-1][2] - result[:, :, :frames]).abs().max().item() < 1e-5, "last preview != output"
    print(f"ok {label}: {len(shown)} previews over {len(tiles)} tile steps, each on the true "
          "denoised picture; output unchanged")


step_fn_before = ltxv._one_sampler_step
# Spatial tiles on a grid that moves every step (grid_cycle 2 needs overlap below 0.5 here),
# plus a guide frame the preview must leave out.
run("moving grid + guide", frames=3, guides=1, overlap=0.25, tile_frames=0)
# Temporal windows (the Video Detailer's path): 17-frame windows over 5 latent frames.
run("temporal windows", frames=5, guides=0, overlap=0.5, tile_frames=17)
run("fixed grid", frames=3, guides=1, overlap=0.5, tile_frames=0)
assert ltxv._one_sampler_step is step_fn_before, "the sampler's step function was not put back"

# Patching twice is a no-op.
patched = ltxv.LTXVTiledFusionSampler.sample
tfp.patch(ltxv.LTXVTiledFusionSampler, ltxv)
assert ltxv.LTXVTiledFusionSampler.sample is patched


# A loop that lost its locals: previews off with one warning, sampling untouched.
class _Renamed:
    def sample(self, model, sigmas):
        for i in range(len(sigmas) - 1):
            _Renamed.module._one_sampler_step(i)
        return ({"samples": torch.zeros(1, 1, 1, 1, 1)},)


_Renamed.module = types.SimpleNamespace(_one_sampler_step=lambda i: i)
warnings = []
logging.getLogger().addHandler(type("H", (logging.Handler,), {"emit": lambda self, r: warnings.append(r.getMessage())})())
calls = []
tfp.patch(_Renamed, _Renamed.module, make_callback=lambda m, n: lambda *a: calls.append(a))
out = _Renamed().sample(_Model(), SIGMAS)
assert out[0]["samples"].shape == (1, 1, 1, 1, 1) and not calls
assert sum("live previews off" in w for w in warnings) == 1, warnings
print("ok: renamed locals -> one warning, no previews, sampling unaffected")


# ── The real roads, end to end (only with the decoder path as the 2nd argument) ─────────────
# The DEFAULT callback: core's previewer the way Cubric Studio runs ComfyUI (--preview-method
# taesd, so LTX's colour preview) and an MpiVideoSamplingPreview wrapper on the model with the
# real taeltx2_3. Counts what would go out on the websocket.
if TAELTX:
    import comfy.cli_args
    import comfy.patcher_extension
    import comfy.utils

    comfy.cli_args.args.preview_method = comfy.cli_args.LatentPreviewMethod.TAESD
    preview = importlib.import_module("mpinodes.preview")

    class _Server:
        last_node_id = "53"
        client_id = None

        def __init__(self):
            self.sent = []

        def send_sync(self, event, data, sid=None):
            self.sent.append(event)

    srv = _Server()
    preview.server.PromptServer.instance = srv
    core = []
    comfy.utils.set_progress_bar_global_hook(
        lambda value, total, image, node_id=None, **_: core.append(image is not None))

    vae = preview._load_tiny_vae(TAELTX)
    vae.first_stage_model.to("cpu")
    # Through the real node, so the wrapper sits where ComfyUI's ModelPatcher keeps it
    # (`wrappers`), not hand-placed in model_options: a hand-placed one passed here while a real
    # run found nothing (MPI-1737, 2026-12-03).
    model = preview.MpiVideoSamplingPreview().doit(_Model(), vae, 16, 0)[0]
    assert not model.model_options, "the node must not need model_options to be found"

    class _Fresh(ltxv.LTXVTiledFusionSampler):
        pass
    _Fresh.sample = ltxv.LTXVTiledFusionSampler.sample.__wrapped__  # the unpatched upstream
    tfp.patch(_Fresh, ltxv)  # default callback

    args = inputs(frames=3, guides=1, overlap=0.5, tile_frames=0, channels=128)
    args["model"] = model
    _Fresh().sample(**args)

    clip = (3 - 1) * 8 + 1  # 3 latent frames decode to 17 pictures; the guide frame is not shown
    images = [e for e in srv.sent if e != "VHS_latentpreview"]
    assert srv.sent[0] == "VHS_latentpreview" and srv.sent.count("VHS_latentpreview") == 1, srv.sent[:3]
    assert len(images) == 4 * clip, f"{len(images)} tiny-VAE frames, want 4 steps x {clip}"
    assert sum(core) == 4, f"{sum(core)} colour previews from core, want one per step"
    print(f"ok real roads: 1 clip marker, {len(images)} taeltx2_3 frames (4 x {clip}), "
          f"{sum(core)} core colour previews")

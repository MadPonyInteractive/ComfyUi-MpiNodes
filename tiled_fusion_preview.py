"""Live previews for ComfyUI-LTXVideo's LTXVTiledFusionSampler (Cubric Studio MPI-1737).

That sampler owns its own denoise loop: at every step it calls `sampler.sampler_function` once
per tile with `callback=None`, blends the stepped tiles onto one canvas and ticks a bare
`ProgressBar`. It never builds `latent_preview.prepare_callback` and never runs `outer_sample`,
so NO preview leaves the engine: not core's colour preview, and not an OUTER_SAMPLE previewer
such as `MpiVideoSamplingPreview` wired on its model. A Video Detailer face run or an LTX 2.5
Upscale showed "Generating..." for minutes with nothing to look at.

This hands that loop a preview without copying or changing its code (it is LTX-2 Community
Licensed; this pack is AGPL). While the sampler runs, its module-level `_one_sampler_step` is
swapped for a pass-through that reads the caller's frame: the sampler's own `step`, `canvas`
and `n_content`. The first tile of step s+1 sees the canvas step s produced, and the step's
denoised picture follows from the two canvases by the Euler update the step just made:

    x_next = x + (sig_next - sig) * (x - x0) / sig   =>   x0 = x - (x_next - x) * sig / (sig_next - sig)

Exact for `euler` (what our graphs feed it), and it survives the tile blend because the blend
is a normalised weighted sum and the update is linear. Another sampler gets the step's implied
x0, still a fair picture. The last step ends at sigma 0, where x0 IS the output.

Each x0 goes to core's previewer (prepare_callback: the colour preview + the step bar) and to
every `MpiVideoSamplingPreview` on the model, which decodes the whole clip through its tiny
TAEHV: the same two roads a SamplerCustomAdvanced run takes.

If a future LTXVideo renames those locals, previews stop with one warning; sampling never does.
No node. `preview.py` installs it when the pack loads and again from MpiVideoSamplingPreview,
whichever first finds the LTXVideo pack loaded (custom-node load order is not fixed).
"""
import functools
import inspect
import logging
import sys

import torch  # type: ignore

_UPSTREAM = "LTXVTiledFusionSampler"
_STEP_FN = "_one_sampler_step"
_LOCALS = ("step", "canvas", "n_content")
_installed = False


class _StepPreview:
    """Turns the fusion loop's canvases into one x0 preview per step."""

    def __init__(self, sigmas, callback):
        self.sigmas = [float(s) for s in sigmas.flatten()]
        self.steps = len(self.sigmas) - 1
        self.callback = callback
        self.prev = None  # (step, canvas at the START of that step, n_content)
        self.off = False

    def observe(self, step_fn):
        @functools.wraps(step_fn)
        def observed(*args, **kwargs):
            if not self.off:
                self._see(sys._getframe(1))
            return step_fn(*args, **kwargs)
        return observed

    def _see(self, frame):
        loc = frame.f_locals
        step, canvas, n = (loc.get(name) for name in _LOCALS)
        if step is None or canvas is None or n is None:
            self._stop(f"{_UPSTREAM} no longer has the locals {_LOCALS}")
            return
        if self.prev is not None and self.prev[0] == step:
            return  # a later tile of the same step: same canvas
        if self.prev is not None:
            self._emit(self.prev[0], self.prev[1], canvas, self.prev[2])
        self.prev = (step, canvas, n)

    def finish(self, x_last):
        """`x_last`: the output back in the sampler's latent space, the end of the last step."""
        if self.prev is None or self.off:
            return
        step, canvas, n = self.prev
        self._emit(step, canvas, x_last.to(canvas.device, canvas.dtype), n)

    def _emit(self, step, x, x_next, n):
        sig, sig_next = self.sigmas[step], self.sigmas[step + 1]
        if sig == sig_next:
            return
        frames = min(n, x.shape[2], x_next.shape[2])
        x = x[:, :, :frames]
        x_next = x_next[:, :, :frames]
        x0 = x - (x_next - x) * (sig / (sig_next - sig))
        try:
            self.callback(step, x0, x_next, self.steps)
        except Exception as exc:
            self._stop(f"preview failed: {exc}")

    def _stop(self, why):
        if not self.off:
            self.off = True
            logging.warning("[MpiNodes] %s live previews off for this run: %s", _UPSTREAM, why)


def _callback(model, steps):
    """Core's colour preview + step bar, then every MpiVideoSamplingPreview on the model."""
    import latent_preview  # type: ignore
    from .preview import tiny_previewers

    core = latent_preview.prepare_callback(model, steps)
    tiny = tiny_previewers(model)

    def callback(step, x0, x, total_steps):
        for push in tiny:
            push(x0)
        core(step, x0, x, total_steps)
    return callback


def patch(cls, module, make_callback=None):
    """Wrap `cls.sample` so its loop previews. Safe to call again.

    `make_callback(model, steps)` is for tests; the default is core's previewer + ours.
    """
    if getattr(cls.sample, "_mpi_tiled_fusion_preview", False):
        return
    if not callable(getattr(module, _STEP_FN, None)):
        logging.warning("[MpiNodes] %s has no %s; live previews not installed", _UPSTREAM, _STEP_FN)
        return
    make_callback = make_callback or _callback
    original = cls.sample
    signature = inspect.signature(original)

    @functools.wraps(original)
    def sample(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        model, sigmas = bound.arguments["model"], bound.arguments["sigmas"]
        tracker = _StepPreview(sigmas, make_callback(model, len(sigmas) - 1))
        step_fn = getattr(module, _STEP_FN)
        setattr(module, _STEP_FN, tracker.observe(step_fn))
        try:
            result = original(self, *args, **kwargs)
        finally:
            setattr(module, _STEP_FN, step_fn)
        with torch.inference_mode():
            tracker.finish(model.model.process_latent_in(result[0]["samples"]))
        return result

    sample._mpi_tiled_fusion_preview = True
    cls.sample = sample


def install():
    """Patch the LTXVideo sampler once it is loaded. Safe to call again."""
    global _installed
    if _installed:
        return
    try:
        import nodes  # type: ignore
    except Exception:
        return
    cls = nodes.NODE_CLASS_MAPPINGS.get(_UPSTREAM)
    module = sys.modules.get(getattr(cls, "__module__", None) or "")
    if cls is None or module is None:
        return  # not loaded yet, or not installed
    patch(cls, module)
    _installed = True

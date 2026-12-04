"""Reference token pruning for Qwen-Image 2.1 (Cubric Studio MPI-1755): MpiFlux3PruneRefs' idea on Qwen-Image 2.1.

The keep masks are h3_prune's torch codec mask through flux3_prune.token_keep: one decision per 32 px, and Qwen-Image
2.1's tokens are 16 px like FLUX 3's, so each decision covers the 2 x 2 tokens under it. Reference 1 (picture 1, the
picture being edited) stays dense by default.

How core feeds references (comfy/ldm/qwen_image21/model.py `build_sequence`): the text with each reference spliced in
at its slot, the target last. Every row carries its own 3-axis rope id (a reference: its frame index, then rows and
columns centred on the target), so dropping rows moves no other row. Text pieces are block-causal; their masks are
rebuilt on the shorter prefix. The wrapper wraps `build_sequence` for one forward: hidden, pe and segments come back
pruned, and the rest of the forward (prefix cache included) runs on the shorter sequence.

The prefix cache: with QwenImage21Cache on `cpu` or `gpu` (what the shipped graphs set since MPI-1749), the cache is
sized from the real, pruned prefix. On `auto` under dynamic VRAM, core pre-sizes the cache slot from the UNPRUNED
conditioning before sampling; a pruned prefix would not fit it, so the wrapper then leaves the model unpruned and says
so in the log.
"""
import torch

try:
    from .flux3_prune import token_keep
    from .h3_prune import _pool
except ImportError:  # loaded outside the package (tests)
    from flux3_prune import token_keep
    from h3_prune import _pool

KEY = "mpi_qwen21_prune"
SLOTS = 10


def _log(msg):
    print("[MpiQwen21PruneRefs] " + msg, flush=True)


def reference_keeps(shapes, images, dense_first=True):
    """Reference latent shapes (h, w) in core's order + the pictures behind them -> per reference a flat bool keep,
    or None to leave it dense."""
    out = []
    for i, (h, w) in enumerate(shapes):
        if i >= len(images) or (dense_first and i == 0):
            out.append(None)
        else:
            out.append(token_keep(images[i], h, w))
    if len(images) > len(shapes):
        _log(f"{len(images)} picture(s) wired, the conditioning has {len(shapes)}: the extra ones are ignored")
    return out


class PruneWrapper:
    """DIFFUSION_MODEL wrapper. `keeps` is a Future of reference_keeps' list (or the list); `expect` the (h, w) of
    each reference latent it was computed for."""

    def __init__(self, keeps, expect):
        self._keeps = keeps
        self.expect = [tuple(int(v) for v in s) for s in expect]
        self._resolved = None
        self._told = False

    def keeps(self):
        if self._resolved is None:
            keeps = self._keeps
            if not isinstance(keeps, list):
                import time
                t0 = time.perf_counter()
                keeps = keeps.result()
                waited = time.perf_counter() - t0
                if waited > 0.05:
                    _log(f"waited {waited:.1f} s for the reference masks")
            self._resolved = [torch.ones(h * w, dtype=torch.bool) if k is None else k
                              for (h, w), k in zip(self.expect, keeps)]
            rows = sum(k.numel() for k in self._resolved)
            kept = sum(int(k.sum()) for k in self._resolved)
            _log(f"reference rows {rows} -> {kept} | " + ", ".join(
                f"{h}x{w}:{int(k.sum())}" for (h, w), k in zip(self.expect, self._resolved)))
        return self._resolved

    def check(self, shapes):
        shapes = [tuple(int(v) for v in s) for s in shapes]
        if shapes != self.expect:
            raise RuntimeError("MpiQwen21PruneRefs: the references being sampled are not the ones in the conditioning "
                               f"wired into it ({shapes} vs {self.expect})")

    def __call__(self, executor, x, timestep, context, ref_latents, image_slots, transformer_options, *args, **kwargs):
        model = executor.class_obj
        refs = list(ref_latents or [])
        if not refs or not hasattr(model, "build_sequence"):
            return executor(x, timestep, context, ref_latents, image_slots, transformer_options, *args, **kwargs)
        if kwargs.get("prefix_cache") is not None:
            if not self._told:
                self._told = True
                _log("the prefix cache was sized for every reference row (QwenImage21Cache device auto): not pruning. "
                     "Set its device to cpu or gpu to prune.")
            return executor(x, timestep, context, ref_latents, image_slots, transformer_options, *args, **kwargs)
        self.check([r.shape[-2:] for r in refs])
        keeps = self.keeps()
        build = model.build_sequence

        def build_sequence(x_, context_, refs_, slots_):
            hidden, pe, segments = build(x_, context_, refs_, slots_)
            keep = torch.ones(hidden.shape[1], dtype=torch.bool)
            ref_i = 0
            for start, end, mask in segments[:-1]:  # the last segment is the target
                if mask is None:
                    keep[start:end] = keeps[ref_i]
                    ref_i += 1
            if ref_i != len(keeps):
                raise RuntimeError(f"MpiQwen21PruneRefs: {ref_i} reference block(s) in the sequence, {len(keeps)} masks")
            new, length = [], 0
            for start, end, mask in segments:
                n = int(keep[start:end].sum())
                new.append((length, length + n, None if mask is None else
                            torch.ones((n, length + n), dtype=torch.bool, device=hidden.device).tril(length)))
                length += n
            k = keep.to(hidden.device)
            return hidden[:, k], pe[:, k].contiguous(), new

        model.build_sequence = build_sequence
        try:
            return executor(x, timestep, context, ref_latents, image_slots, transformer_options, *args, **kwargs)
        finally:
            delattr(model, "build_sequence")


def _is_blank(image):
    try:
        from .h3 import is_blank_image
    except ImportError:  # loaded outside the package (tests)
        from h3 import is_blank_image
    return is_blank_image(image)


class MpiQwen21PruneRefs:
    @classmethod
    def INPUT_TYPES(cls):
        optional = {f"image_{i}": ("IMAGE", {"tooltip": "The picture wired into the same slot of Text Encode Qwen Image 2.1."})
                    for i in range(1, SLOTS + 1)}
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING", {"tooltip": "The conditioning from Text Encode Qwen Image 2.1 (only read: which references, at what size)."}),
                "enabled": ("BOOLEAN", {"default": True}),
                "dense_first": ("BOOLEAN", {"default": True,
                                            "tooltip": "Never prune picture 1 (an edit's picture being edited)."}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("MODEL",)
    CATEGORY = "MpiNodes/Utils"
    DESCRIPTION = (
        "Qwen-Image 2.1 reference token pruning: drops the reference tokens a video codec would spend nothing on "
        "(flat areas, plain backdrops) before the transformer runs, so each reference picture costs fewer rows at "
        "every step and a smaller prefix cache. Wire the same pictures as Text Encode Qwen Image 2.1, in the same "
        "slots. Needs QwenImage21Cache on cpu or gpu (on auto it leaves the model unpruned)."
    )
    FUNCTION = "doit"

    def doit(self, model, positive, enabled, dense_first=True, **kwargs):
        if not enabled:
            return (model,)
        refs = next((c[1]["reference_latents"] for c in positive if c[1].get("reference_latents")), [])
        if not refs:
            _log("no references in the conditioning: model untouched")
            return (model,)
        shapes = [tuple(int(v) for v in r.shape[-2:]) for r in refs]
        images = [kwargs[f"image_{i}"] for i in range(1, SLOTS + 1) if not _is_blank(kwargs.get(f"image_{i}"))]
        future = _pool().submit(reference_keeps, shapes, images, dense_first)
        import comfy.patcher_extension
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, PruneWrapper(future, shapes))
        _log(f"{len(images)} picture(s) for {len(shapes)} reference(s), dense first {dense_first}")
        return (m,)

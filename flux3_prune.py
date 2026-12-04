"""Reference token pruning for FLUX 3 Image Klein (Cubric Studio MPI-1748): MpiH3PruneRefs' idea on FLUX 3.

The keep masks are h3_prune's own torch codec mask (`picture_keep`): it decides per 32 px, and FLUX 3's tokens are
16 px, so each decision covers the 2 x 2 tokens under it. Reference 1 (picture 1, the canvas being edited) stays dense
by default.

How core feeds references (comfy/ldm/flux3/model.py): every reference is embedded by `emb_in["image_cond"]`, run alone
through the early `image_cond` blocks at t = 0, then joins `[image, image_cond, text]` in the single blocks at every
step, with full attention (no mask, no segments). A reference token's rope id is `(0, row / 2, col / 2, -1 - i)`, set
by its own place only, so a dropped row moves no other row: the wrapper slices the reference rows and `ref_ids` with
one mask and the kept rows keep their positions. Two paths:
- base weight: `extra_conds` runs the early blocks once (`ref_states`, every reference row); the wrapper drops rows
  from `ref_states`, before the single blocks;
- Turbo (a flow map): the early blocks run inside every step; the wrapper drops rows at the `image_cond` embedding,
  so the early blocks run on the kept rows too.
"""
import numpy as np
import torch

try:
    from .h3_prune import _pool, picture_keep
except ImportError:  # loaded outside the package (tests)
    from h3_prune import _pool, picture_keep

KEY = "mpi_flux3_prune"


def _log(msg):
    print("[MpiFlux3PruneRefs] " + msg, flush=True)


def _fit(image, h, w):
    """The picture at the pixels behind a latent of h x w 16 px tokens. MpiFlux3References already resized it (core's
    ReferenceMultiLatent, lanczos) and the VAE drops a remainder under 16 px; a lanczos fit to h*16 x w*16 is within
    one token of that, under the mask's 32 px grain."""
    image = image[:1, :, :, :3]
    if image.shape[1] == h * 16 and image.shape[2] == w * 16:
        return image
    import comfy.utils
    return comfy.utils.common_upscale(image.movedim(-1, 1), w * 16, h * 16, "lanczos", "disabled").movedim(1, -1)


def token_keep(image, h, w):
    """Picture -> flat bool keep over its h x w FLUX 3 tokens (row-major, as core flattens a latent)."""
    keep = picture_keep(_fit(image, h, w))[0].numpy()  # [ceil(h / 2), ceil(w / 2)] decisions of 32 px
    return torch.from_numpy(np.kron(keep, np.ones((2, 2), dtype=bool))[:h, :w].reshape(-1).copy())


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

    def __init__(self, keeps, expect, min_tokens=0):
        self._keeps = keeps
        self.expect = [tuple(int(v) for v in s) for s in expect]
        self.min_tokens = int(min_tokens)
        self._keep = None
        self._dev = {}
        self._skip = None

    def skip(self, image_rows, text_rows):
        """True when pruning would take the joint sequence [image, references, text] from at or over `min_tokens` to
        under it: BlockSparseAttention (sol-attn) runs dense under its own min_tokens, and its dense fallback skips the
        model's preferred attention (core wrap_attn), so crossing the line costs more than the rows save (MPI-1748)."""
        if self._skip is None:
            full = image_rows + self._keep.numel() + text_rows
            pruned = image_rows + int(self._keep.sum()) + text_rows
            self._skip = bool(self.min_tokens) and pruned < self.min_tokens <= full
            if self._skip:
                _log(f"joint sequence {full} -> {pruned} would cross min_tokens {self.min_tokens}: not pruning")
        return self._skip

    def keep(self, device):
        if self._keep is None:
            keeps = self._keeps
            if not isinstance(keeps, list):
                import time
                t0 = time.perf_counter()
                keeps = keeps.result()
                waited = time.perf_counter() - t0
                if waited > 0.05:
                    _log(f"waited {waited:.1f} s for the reference masks")
            parts = [torch.ones(h * w, dtype=torch.bool) if k is None else k for (h, w), k in zip(self.expect, keeps)]
            self._keep = torch.cat(parts)
            _log(f"reference rows {self._keep.numel()} -> {int(self._keep.sum())} | " + ", ".join(
                f"{h}x{w}:{h * w if k is None else int(k.sum())}" for (h, w), k in zip(self.expect, keeps)))
        if device not in self._dev:
            self._dev[device] = self._keep.to(device)
        return self._dev[device]

    def check(self, shapes):
        shapes = [tuple(int(v) for v in s) for s in shapes]
        if shapes != self.expect:
            raise RuntimeError("MpiFlux3PruneRefs: the references being sampled are not the ones in the conditioning "
                               f"wired into it ({shapes} vs {self.expect})")

    def __call__(self, executor, x, timestep, context, ref_latents, transformer_options, *args, **kwargs):
        model = executor.class_obj
        ref_states = kwargs.get("ref_states")
        if ref_states is None and not ref_latents or not hasattr(model, "ref_ids"):
            return executor(x, timestep, context, ref_latents, transformer_options, *args, **kwargs)
        patched = []
        image_rows = int(x.shape[-2]) * int(x.shape[-1])
        if ref_states is not None:  # base weight: early blocks already ran in extra_conds
            self.check(kwargs["ref_shapes"])
            keep = self.keep(ref_states.device)
            if self.skip(image_rows, int(kwargs["txt_states"].shape[1])):
                return executor(x, timestep, context, ref_latents, transformer_options, *args, **kwargs)
            kwargs = dict(kwargs)
            kwargs["ref_states"] = ref_states[:, keep]
        else:  # Turbo: early blocks run in this call, on the kept rows only
            self.check([r.shape[-2:] for r in ref_latents])
            keep = self.keep(x.device)
            if self.skip(image_rows, int(context.shape[1])):
                return executor(x, timestep, context, ref_latents, transformer_options, *args, **kwargs)
            emb = model.emb_in["image_cond"]
            emb_forward = emb.forward
            emb.forward = lambda t: emb_forward(t)[:, keep.to(t.device)]
            patched.append((emb, "forward"))
        ref_ids = model.ref_ids
        model.ref_ids = lambda s, device: ref_ids(s, device)[keep.to(device)]
        patched.append((model, "ref_ids"))
        try:
            return executor(x, timestep, context, ref_latents, transformer_options, *args, **kwargs)
        finally:
            for obj, name in patched:
                delattr(obj, name)


def _is_blank(image):
    try:
        from .h3 import is_blank_image
    except ImportError:  # loaded outside the package (tests)
        from h3 import is_blank_image
    return is_blank_image(image)


class MpiFlux3PruneRefs:
    @classmethod
    def INPUT_TYPES(cls):
        optional = {f"ref_image_{i}": ("IMAGE", {"tooltip": "The picture wired into the same slot of MpiFlux3References."})
                    for i in range(10)}
        optional["min_tokens"] = ("INT", {"default": 0, "min": 0, "max": 1 << 20, "tooltip":
                                          "Do not prune when it would take the joint sequence (image + references + "
                                          "text) under this many tokens while the unpruned one is at or over it. Set it "
                                          "to the sparse-attention node's min_tokens: under that line attention runs "
                                          "dense, which is slower than the rows saved. 0 = always prune."})
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING", {"tooltip": "The conditioning from MpiFlux3References (only read: which references, at what size)."}),
                "enabled": ("BOOLEAN", {"default": True}),
                "dense_first": ("BOOLEAN", {"default": True,
                                            "tooltip": "Never prune the first reference (an edit's picture 1: the picture being edited)."}),
            },
            "optional": optional,
        }

    RETURN_TYPES = ("MODEL",)
    CATEGORY = "MpiNodes/Utils"
    DESCRIPTION = (
        "FLUX 3 Image Klein reference token pruning: drops the reference tokens a video codec would spend nothing on "
        "(flat areas, plain backdrops) before the transformer runs, so each reference costs fewer rows at every step. "
        "Wire the same pictures as MpiFlux3References, in the same slots. The masks are worked out on the CPU while "
        "the model loads."
    )
    FUNCTION = "doit"

    def doit(self, model, positive, enabled, dense_first=True, min_tokens=0, **kwargs):
        if not enabled:
            return (model,)
        refs = next((c[1]["reference_latents"] for c in positive if c[1].get("reference_latents")), [])
        if not refs:
            _log("no references in the conditioning: model untouched")
            return (model,)
        shapes = [tuple(int(v) for v in r.shape[-2:]) for r in refs]
        images = [kwargs[f"ref_image_{i}"] for i in range(10) if not _is_blank(kwargs.get(f"ref_image_{i}"))]
        future = _pool().submit(reference_keeps, shapes, images, dense_first)
        import comfy.patcher_extension
        m = model.clone()
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, PruneWrapper(future, shapes, min_tokens))
        _log(f"{len(images)} picture(s) for {len(shapes)} reference(s), dense first {dense_first}")
        return (m,)

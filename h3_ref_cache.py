"""MiniMax H3 Reference: read the reference pictures once, re-read only the prompt.

Core encodes '<Picture 1>: [picture] <Picture 2>: [picture] ... prompt' in ONE pass of the
32B text encoder, so a changed prompt re-reads every picture. Two character sheets at the
'max' size are ~13,000 picture tokens: 165 s on a 16 GB card with the encoder already loaded,
for a prompt of 50 tokens (Cubric Studio MPI-2038).

The encoder is causal and the pictures come first, so their rows cannot depend on the prompt.
This module reads the picture part once, keeps every layer's keys and values in system RAM,
and reads each new prompt alone on top of them: ~3 s, picture rows bit-identical to core's
one pass, prompt rows equal to float noise (relative 4e-6).

`KeptPictureClip` wraps the CLIP handed to core's MiniMaxH3ReferenceToVideo, so core still
owns the picture sizing and the reference latents; only its tokenize + encode pair is served
from here. Anything this module does not recognise (an older core, a hooked or re-layered
CLIP, too little RAM to keep a read) goes to core's own one-pass encode unchanged.

What core's forward cannot do by itself, and the two forward hooks here do for it:
  * a multi-token continue: `Llama2_.forward` builds a SQUARE causal mask of (kept + new)
    rows, but only the new rows ask - the mask is cut to them;
  * a cache off the GPU: its FixedKV cache writes a multi-token pass from row 0 and lives in
    VRAM. The tuple cache is used, each layer's part moved to RAM as it is made and back to
    the GPU only while that layer runs.

The kept read belongs to the encoder FILE, not the CLIP object: the engine's RAM-pressure
cache lets go of a loader's output between two prompts and loads it again (cheap, the file is
mapped), so an object-keyed read never survived to the next prompt in the app. It is dropped
when its pictures fall out of the two newest sets, and when the engine frees its memory (the
/free call with free_memory, which resets the executor: the host app sends it when another
model family comes in). NOT on unload_all_models: a graph's own MpiClearVram calls that on
every run, and a read dropped there never reached the next prompt either.
"""

import contextlib
import hashlib
import os
import time

# Newest last. Each: {"key", "hidden", "kv", "info", "rows", "gb"}.
_KEPT = []
MAX_KEPT = 2          # Upscale High reads the same pictures at two sizes
RAM_FLOOR_GB = 10.0   # never keep a read that would leave less system RAM than this
_said = set()


def _log(msg, once=False):
    if once:
        if msg in _said:
            return
        _said.add(msg)
    print("[MpiH3References] " + msg)


def tensor_digest(t):
    a = t.detach().to("cpu").contiguous().numpy()
    return hashlib.blake2b(a.data, digest_size=16).hexdigest()


def items_key(ref_items):
    """Identity of the reference part: every item's kind, order, size and pixels."""
    key = []
    for item in ref_items:
        data = item.get("data")
        if data is None:
            key.append((item["type"],))
        else:
            ts = tuple(item["timestamps"]) if item.get("timestamps") is not None else None
            key.append((item["type"], tuple(data.shape), tensor_digest(data), ts))
    return tuple(key)


def source_key(ref_images, ref_videos, ref_video_audios, ref_audios, *settings):
    """Identity of the references as the NODE received them, before it levels or sizes them.

    The levelling offset comes off a GPU VAE round trip: keyed on the levelled pixels, one
    float bit of difference between two runs would read every picture again.
    """
    key = [("image", name, tuple(t.shape), tensor_digest(t)) for name, t in ref_images.items()]
    # a clip is told apart by every 8th frame: hashing 15 s of float video costs seconds
    key += [("video", name, tuple(t.shape), tensor_digest(t[::8])) for name, t in ref_videos.items()]
    key += [("audio", name) for name in list(ref_video_audios) + list(ref_audios)]
    return tuple(key) + tuple(settings)


def estimate_rows(ref_items):
    """Picture tokens the encoder will see: one per 32x32 px, per picture or 2-frame video block."""
    rows = 0
    for item in ref_items:
        data = item.get("data")
        if data is None:
            continue
        per = max(1, data.shape[-3] // 32) * max(1, data.shape[-2] // 32)
        blocks = 1 if item["type"] == "image" else (data.shape[0] + 1) // 2
        rows += per * blocks
    return rows


def kv_gb(rows, config):
    return rows * config.num_hidden_layers * 2 * config.num_key_value_heads * config.head_dim * 4 / 1024 ** 3


def _available_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1024 ** 3
    except Exception:  # no psutil: cannot tell, do not block
        return float("inf")


# ---------------------------------------------------------------------------
# The two passes over core's Llama2_ (testable on a tiny model, no CLIP needed)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _attention_hooks(llama):
    from comfy.text_encoders.llama import Attention

    def pre(module, args, kwargs):
        past = kwargs.get("past_key_value")
        if past is None:
            return None
        x = kwargs["hidden_states"]
        if past[2] == 0:
            kwargs["past_key_value"] = ()       # the picture pass: nothing kept yet
        else:
            k, v, n = past
            kwargs["past_key_value"] = (k.to(x.device, non_blocking=True), v.to(x.device, non_blocking=True), n)
            mask = kwargs.get("attention_mask")
            if mask is not None and mask.shape[-2] != x.shape[1]:
                kwargs["attention_mask"] = mask[..., -x.shape[1]:, :]   # only the new rows ask
        module._mpi_kept = past
        return args, kwargs

    def post(module, args, kwargs, output):
        past = getattr(module, "_mpi_kept", None)
        if past is None:
            return None
        module._mpi_kept = None
        out, present = output
        if past[2] == 0:
            k, v, n = present
            return out, (k.to("cpu"), v.to("cpu"), n)   # keep this layer's part in RAM
        return out, past                                # a continue never grows the kept read

    handles = []
    for mod in llama.modules():
        if isinstance(mod, Attention):
            handles.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
            handles.append(mod.register_forward_hook(post, with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def read_kept(llama, embeds, **forward):
    """Read the reference part. Returns (hidden rows, per-layer (key, value, rows) in RAM)."""
    import torch
    empty = torch.empty(0)
    past = [(empty, empty, 0) for _ in llama.layers]
    with _attention_hooks(llama):
        x, _, kv = llama(None, embeds=embeds, dtype=torch.float32, past_key_values=past, **forward)
    return x, kv


def read_after(llama, embeds, kv, **forward):
    """Read new rows on top of a kept read. Returns their hidden rows only."""
    import torch
    with _attention_hooks(llama):
        x, _, _ = llama(None, embeds=embeds, dtype=torch.float32, past_key_values=list(kv), **forward)
    return x


# ---------------------------------------------------------------------------
# The CLIP side
# ---------------------------------------------------------------------------

def encoder_identity(clip):
    """The text encoder as loaded from disk: its file(s) and how it was loaded. None when unknown."""
    init = getattr(clip.patcher, "cached_patcher_init", None)
    try:
        paths, _, clip_type, options = init[1][:4]
        files = tuple((os.path.normcase(os.path.abspath(f)), os.path.getsize(f), os.path.getmtime(f)) for f in paths)
    except (TypeError, IndexError, ValueError, OSError):
        return None
    return files + (repr(clip_type), repr(sorted((k, repr(v)) for k, v in (options or {}).items())))


def _drop_with_engine_memory():
    """Empty the kept reads whenever the engine frees its memory (PromptExecutor.reset)."""
    import sys
    executor = getattr(sys.modules.get("execution"), "PromptExecutor", None)   # absent outside a running engine
    if executor is None or getattr(executor.reset, "_mpi_kept_reads", False):
        return
    core = executor.reset

    def reset(self, *args, **kwargs):
        _KEPT.clear()
        return core(self, *args, **kwargs)

    reset._mpi_kept_reads = True
    executor.reset = reset


def unsupported(clip):
    """Why this CLIP must take core's one-pass encode, or None when the kept read applies."""
    try:
        from comfy.text_encoders import llama as _llama, minimax as _minimax, qwen_vl as _qwen_vl
        _llama.Attention, _minimax.token_tags_from_embeds_info, _qwen_vl.qwen2vl_mrope_position_ids
    except (ImportError, AttributeError):
        return "this ComfyUI has no H3 text encoder internals to reuse"
    if getattr(clip.patcher, "forced_hooks", None) is not None:
        return "the CLIP carries hooks"
    if getattr(clip, "layer_idx", None) is not None:
        return "the CLIP's last layer was moved"
    if getattr(clip.patcher, "patches", None):
        return "the CLIP carries LoRA patches"
    if encoder_identity(clip) is None:
        return "the CLIP did not come from a core loader"
    model = clip.cond_stage_model
    sdclip = getattr(model, getattr(model, "clip", ""), None)
    qwen = getattr(sdclip, "transformer", None)
    llama = getattr(qwen, "model", None)
    if sdclip is None or llama is None or not hasattr(llama, "layers") or not hasattr(qwen, "build_image_inputs"):
        return "not the H3 Qwen3-VL text encoder"
    if getattr(sdclip, "layer", None) != "last" or getattr(llama, "norm", None) is not None:
        return "the encoder is not read at its last layer"
    return None


def _find(key):
    for e in _KEPT:
        if e["key"] == key:
            _KEPT.remove(e)
            _KEPT.append(e)
            return e
    return None


def _ready(clip, tokens):
    import comfy.model_management as mm
    clip.cond_stage_model.reset_clip_options()
    clip.load_model(tokens)
    device = clip.patcher.load_device
    clip.cond_stage_model.set_clip_options({"execution_device": device})
    ctx = getattr(mm, "cuda_device_context", None)
    return device, (ctx(device) if ctx is not None else contextlib.nullcontext())


def _light_info(e):
    """A picture's place in the sequence without its deepstack features (~290 MB of VRAM per sheet)."""
    out = {k: v for k, v in e.items() if k != "extra"}
    extra = e.get("extra")
    grid = extra["grid"] if isinstance(extra, dict) else extra
    out["extra"] = None if grid is None else {"grid": grid.to("cpu")}
    return out


def _ids(clip, tokens):
    return [t[0] for t in tokens[clip.cond_stage_model.clip][0]]


def encode_kept(clip, text, ref_items, source=None):
    """Same result as clip.encode_from_tokens_scheduled(clip.tokenize(text, minimax_ref_items=ref_items)).

    `source` names the references upstream of any processing (see source_key); without it the
    items' own pixels do.
    """
    import torch
    import comfy.model_management as mm
    from comfy.text_encoders.minimax import token_tags_from_embeds_info
    from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids

    model = clip.cond_stage_model
    sdclip = getattr(model, model.clip)
    qwen = sdclip.transformer
    llama = qwen.model
    sizes = tuple(tuple(i["data"].shape) if i.get("data") is not None else i["type"] for i in ref_items)
    key = (encoder_identity(clip), sizes, source if source is not None else items_key(ref_items))

    entry = _find(key)
    if entry is None:
        if _KEPT:
            _log("no kept read is for these references (%d kept): reading them" % len(_KEPT))
        need = kv_gb(estimate_rows(ref_items), llama.config)
        free = _available_gb()
        if free - need < RAM_FLOOR_GB:
            _log("picture read not kept: it needs %.1f GB of RAM and %.1f GB is free" % (need, free))
            return clip.encode_from_tokens_scheduled(clip.tokenize(text, minimax_ref_items=ref_items))
        while len(_KEPT) >= MAX_KEPT:      # make room before the new read lands in RAM
            _KEPT.pop(0)
        t0 = time.perf_counter()
        tokens = clip.tokenize("", minimax_ref_items=ref_items)
        device, ctx = _ready(clip, tokens)
        with ctx:
            embeds, _, _, info = sdclip.process_tokens([_ids(clip, tokens)], device)
            pos, vmask, deep = qwen.build_image_inputs(embeds, info)
            hidden, kv = read_kept(llama, embeds, position_ids=pos, embeds_info=info,
                                   visual_pos_masks=vmask, deepstack_embeds=deep)
        gb = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v, _ in kv) / 1024 ** 3
        entry = {"key": key, "hidden": hidden.float().to("cpu"), "kv": kv,
                 "info": [_light_info(e) for e in info], "rows": embeds.shape[1], "gb": gb}
        _KEPT.append(entry)
        _drop_with_engine_memory()
        _log("pictures read: %d tokens in %.0f s, kept in %.1f GB of RAM for the next prompt"
             % (entry["rows"], time.perf_counter() - t0, gb))
    else:
        _log("pictures not read again: %d tokens reused, only the prompt is read" % entry["rows"])

    rows = entry["rows"]
    cond = entry["hidden"]
    total = rows
    if text:
        tokens = clip.tokenize(text)
        device, ctx = _ready(clip, tokens)
        with ctx:
            embeds, _, _, _ = sdclip.process_tokens([_ids(clip, tokens)], device)
            total = rows + embeds.shape[1]
            pos = qwen2vl_mrope_position_ids(entry["info"], total, device)
            x = read_after(llama, embeds, entry["kv"], position_ids=None if pos is None else pos[:, rows:], embeds_info=[])
        cond = torch.cat([cond, x.float().to("cpu")], dim=1)
    out = {"pooled_output": None, "minimax_token_tags": token_tags_from_embeds_info(total, entry["info"])}
    clip.add_hooks_to_dict(out)
    return [[cond.to(mm.intermediate_device()), out]]


class _Pending:
    """What core asked to tokenize, held until it asks to encode it."""
    def __init__(self, text, ref_items, kwargs):
        self.text, self.ref_items, self.kwargs = text, ref_items, kwargs


class KeptPictureClip:
    """A CLIP as core's H3 reference node sees it, with the reference part read once."""

    def __init__(self, clip, source=None):
        self._clip = clip
        self._source = source

    def __getattr__(self, name):
        return getattr(self._clip, name)

    def tokenize(self, text, **kwargs):
        items = kwargs.get("minimax_ref_items")
        if items and set(kwargs) == {"minimax_ref_items"}:
            why = unsupported(self._clip)
            if why is None:
                return _Pending(text, items, kwargs)
            _log("picture read not kept: " + why, once=True)
        return self._clip.tokenize(text, **kwargs)

    def encode_from_tokens_scheduled(self, tokens, *args, **kwargs):
        if isinstance(tokens, _Pending):
            if not args and not kwargs:
                return encode_kept(self._clip, tokens.text, tokens.ref_items, self._source)
            tokens = self._clip.tokenize(tokens.text, **tokens.kwargs)
        return self._clip.encode_from_tokens_scheduled(tokens, *args, **kwargs)

"""Sampling nodes.

`MpiWindowedSampler` exists because a video DiT's attention cost scales with
T x H x W, so a clip that fits at one duration OOMs at another with every other
setting identical. Measured on MiniMax H3 at 2K (latent 92x160) on a 16GB card:
T=27 samples fine, T=32 and T=37 both OOM inside
`comfy_kitchen.prequantize_int8_attention`. H3's own trained minimum is 124
frames -- T=37. So the model's SHORTEST trained clip is the one the card cannot
refine, and no parameter fixes it: lowering the upscale factor moves cost into
stage 1 without touching stage-2 peak, which is set by the OUTPUT latent size.

Windowing is sound HERE, and would not be for a first-pass generation, because
this is a REFINE. The latent arrives globally coherent -- motion, identity and
framing were all decided upstream -- and a short sigma schedule only adds local
detail. Every window reads the same source and the same noise, so two windows
cannot disagree about content the way two independent generations would.
"""
import contextlib
import inspect

import torch  # type: ignore
from tqdm.auto import tqdm  # type: ignore

import comfy.model_management  # type: ignore
import comfy.sample  # type: ignore
import comfy.samplers  # type: ignore
import comfy.utils  # type: ignore
import latent_preview  # type: ignore
from comfy.nested_tensor import NestedTensor  # type: ignore

try:
    from .h3_keyframes import window_keyframes
except ImportError:  # run outside the package (tests)
    from h3_keyframes import window_keyframes


def latent_to_frames(t, grid, ratio, causal=False):
    """Video frames a run of `t` latent frames carries.

    H3 packs `(1, 4, 4, 4, 4)` video frames per latent frame, indexed by the
    ABSOLUTE latent position mod 5 -- see `MiniMaxH3AV.fix_empty_latent` in
    comfy/latent_formats.py. So every `grid`-th token is short and the rest carry
    the model's `temporal_downscale_ratio`. Verified against the two clip lengths
    this card has measured: T=37 -> 124 frames and T=22 -> 73.

    `causal` is LTXV's layout: the causal VAE encodes the clip's FIRST frame
    alone and every later latent frame carries `ratio` (8), so T latent frames
    are 8(T-1)+1 video frames and a cut may fall anywhere (`grid` 1).

    With `grid=1` and no `causal` there is no packing model, so this is the
    identity and the node's frame widgets are really counting latent frames. The
    info output says which of the two happened rather than leaving it to be guessed.
    """
    if causal:
        return ratio * t - (ratio - 1) if t > 0 else 0
    return ratio * t - (ratio - 1) * -(-t // grid)


def frames_to_latent(frames, grid, ratio, cap, causal=False):
    """Largest latent run of at most `cap` whose video length fits in `frames`.

    Searched rather than inverted: the exact inverse has to round the same way
    the ceiling above does, and a clip is a few dozen latent frames.
    """
    t = 0
    while t < cap and latent_to_frames(t + 1, grid, ratio, causal) <= frames:
        t += 1
    return t


GIB = 1024 ** 3

# Both measured on MiniMax H3 refines (Cubric Studio MPI-1350), in PIXEL-FRAMES:
# video frames x output pixels. Step time and activation memory follow that one
# number, whatever the picture size: 107 frames at 2.36 M px and 243 at 1.03 M px
# cost the same 111-112 s a step.
#
# Speed: the attention term makes a step grow faster than its frames. On the
# 16 GB card, time per NEW frame (17 shared with the next window) rose from 1.24 s
# a step at 252 M px-frames to 1.61 s at 453 M. Below ~250 M window size barely
# matters: 124 frames at 2K took 471 s in one pass and 468 s in three 56-frame
# windows. H3 windows no longer stop there (Cubric Studio MPI-1866): that cap
# windowed every 2K and 4K clip on ANY card (4K: 51 frames, the 3x-overlap floor),
# so a 7 s portrait 4K clip refined in 9 windows on a 96 GB card using 32 GB, and
# every seam showed. An H3 clip the card holds is
# ONE pass; windows are for memory only. LTX keeps its speed cap below.
# Memory: the largest pass that still ran at full speed was 293 M px-frames on a
# 12 GB card (10.5 GiB usable; 333 M streamed weights over PCIe at 3x the time)
# and 453 M on a 16 GB card (14.6 GiB; 493 M ran out of memory). That line is
# 39 M px-frames per GiB above 3 GiB the engine keeps for itself; 0.9 of it.
FIXED_GIB = 3.0
PX_FRAMES_PER_GIB = 0.9 * 39e6
# LTX: a speed-capped window is at least this many times the overlap where the
# card holds more, or most of each pass would be redone overlap.
MIN_OVERLAPS = 3

# LTX 2.5 stage-2 refines (Cubric Studio MPI-1450), same pixel-frames shape,
# 16 GB card at 13.7 GiB usable: 1920x1088 and 1216x704 land on one curve
# (206 M 22 s a step ... 804 M 211 s), the cost per M px-frames rising from 0.11 s
# to 0.26 s. Fitting that curve over plan_windows, 150-250 M windows finish a
# clip fastest; 200 M is the fastest of them on a 10 s 2K clip (4 windows,
# ~30 % under one pass) and ties elsewhere with fewer seams than 150 M.
LTXV_FASTEST_PX_FRAMES = 200e6
# Memory: 804 M ran at full speed, 1005 M ran out of memory. The weights stream
# (dynamic VRAM), so a GiB holds about twice H3's px-frames: 804 M over the same
# 3 GiB reserve is 75 M per GiB; 0.9 of it. One card measured: at 200 M this only
# binds under ~6 GiB usable.
LTXV_PX_FRAMES_PER_GIB = 0.9 * 75e6


def auto_window_frames(area, usable, overlap_frames=17, ltxv=False, ref_px_frames=0):
    """Window ceiling in VIDEO frames for `area` output pixels (width * height of
    the latent being sampled) on an engine with `usable` bytes of VRAM. H3: the
    most the card holds at full speed, less the H3 reference tokens every pass
    carries whole (`ref_px_frames`). `ltxv`: LTX's measured constants, and its
    fastest size if that is less."""
    if not ltxv:
        budget = max(0.0, usable / GIB - FIXED_GIB) * PX_FRAMES_PER_GIB - ref_px_frames
        return max(1, int(max(0.0, budget) / max(1, area)))
    holds = max(0.0, usable / GIB - FIXED_GIB) * LTXV_PX_FRAMES_PER_GIB / max(1, area)
    fastest = max(LTXV_FASTEST_PX_FRAMES / max(1, area), MIN_OVERLAPS * overlap_frames)
    return max(1, int(min(holds, fastest)))


def h3_ref_px_frames(guider, frames_per_latent, spatial):
    """Pixel-frames of the H3 reference latents (`minimax_refs`, from MiniMaxH3References /
    MpiH3References) the conditioning carries. They ride in EVERY pass and every window
    whole, beside the frames being sampled, so they are a fixed cost the window budget
    must leave room for. Video Edit's refine carries the source clip: a 960x1664 film of
    260 frames planned ONE pass on a 16 GB card because only its own 415 M px-frames were
    counted, then ran out of memory at 14.3 GiB (Cubric Studio MPI-1986). Counted as the
    target is: latent tokens x the clip's video frames per latent x the spatial ratio
    squared."""
    for conds in (getattr(guider, "original_conds", None) or {}).values():
        total = 0
        for c in conds or []:
            refs = c.get("minimax_refs") if isinstance(c, dict) else None
            for r in refs or []:
                lat = r.get("latent") if isinstance(r, dict) else None
                if lat is not None and lat.ndim == 5:
                    total += lat.shape[2] * lat.shape[3] * lat.shape[4]
        if total:
            return int(total * frames_per_latent * spatial * spatial)  # one cond's blocks: they ride once
    return 0


def _aimdo_vram():
    """Bytes ComfyUI's dynamic VRAM (comfy-aimdo) holds: weight pages it evicts on
    its own under pressure, so all of it is the sampler's to take. 0 when the
    engine runs without it."""
    if not getattr(getattr(comfy, "memory_management", None), "aimdo_enabled", False):
        return 0
    import comfy_aimdo.control  # type: ignore
    return comfy_aimdo.control.get_total_vram_usage()


def _card_free(device):
    """Free bytes on the whole card as the driver counts them for EVERY process (NVML),
    plus what this engine's torch allocator holds but is not using; None when the card
    cannot be asked (not CUDA, no pynvml/amdsmi). torch's own free reading
    (mem_get_info, which get_free_memory uses) is this process's view: on Windows,
    driver 621.01, 4 GiB another process held raised nvidia-smi's used by 4.1 GiB and
    left mem_get_info where it was (Cubric Studio MPI-1991)."""
    try:
        if torch.device(device).type != "cuda":
            return None
        stats = torch.cuda.memory_stats(device)
        inactive = stats.get("reserved_bytes.all.current", 0) - stats.get("active_bytes.all.current", 0)
        total = torch.cuda.get_device_properties(device).total_memory
        return total - torch.cuda.device_memory_used(device) + inactive
    except Exception:  # no NVML binding on this engine: keep torch's reading
        return None


def usable_vram(device):
    """(bytes, detail): what the sampler could have on `device` if ComfyUI evicted
    every model - free memory, weights the torch allocator holds for loaded models,
    and dynamic VRAM's weight pages. What else holds the card (the desktop, another
    process) is not counted, which is the point. On a RunPod Pod this runs on the
    Pod's engine, so it measures the Pod's GPU.

    Free memory is the smaller of torch's reading and the card's (`_card_free`): torch
    alone cannot see another program's VRAM on Windows, so windows were sized for an
    empty card and the run paged instead (MPI-1991).

    Dynamic VRAM's pages are counted whole from comfy-aimdo, not per model through
    current_loaded_models: that count read 10.3 GiB usable on 16, 32 and 96 GB
    cards alike (MPI-1866). The detail names each part so a reading can be checked."""
    free = comfy.model_management.get_free_memory(device)
    card = _card_free(device)
    seen = f"{free / GIB:.1f} free"
    if card is not None and card < free:
        seen = f"{card / GIB:.1f} free on the card (this engine alone reads {free / GIB:.1f})"
        free = card
    weights = sum(m.model.model.model_loaded_weight_memory
                  for m in comfy.model_management.current_loaded_models
                  if m.device == device)
    paged = _aimdo_vram()
    usable = free + weights + paged
    return usable, (f"{usable / GIB:.1f} GiB usable VRAM = {seen}"
                    f" + {weights / GIB:.1f} loaded weights + {paged / GIB:.1f} dynamic VRAM")


# Core's BlockSparseAttention (comfy_extras/nodes_sparse_attention.py, "sol-attn" on
# the Cubric H3 refines since MPI-1632) is not what the window sizes above were
# measured with (dense, MPI-1350), and it breaks windows (Cubric Studio MPI-1866):
#  - it takes ONE workspace block of ~32 bytes per px-frame (sol_attn_chunked: a 4K
#    window of 205 frames asked 51.48 GiB and was refused on a 96 GB card with 59 GiB
#    free; 2K 328 frames in one pass, ~37 GiB, ran there);
#  - windows after the first come out speckled, washed and dark, window 1 marked too
#    (RTX 5090, 2K 2-window refines), where one pass of the same clip is clean. An
#    Extend chain with it was "completely destroyed by the last window" (2026-12-02).
# So a windowed pass runs dense, and so does one pass whose workspace would take more
# than SPARSE_SHARE of the card. 96 GB fits the 2K 328-frame pass, not the 4K window;
# a 5090 (30.7 GiB) fits a 5 s 2K pass.
SPARSE_BYTES_PER_PX_FRAME = 32.3
SPARSE_SHARE = 0.5


def sparse_attention_fits(px_frames, usable):
    """Whether one sol-attn pass of `px_frames` (video frames x output px) leaves the
    card room: its workspace block within SPARSE_SHARE of `usable` bytes."""
    return px_frames * SPARSE_BYTES_PER_PX_FRAME <= SPARSE_SHARE * usable


def _sparse_patches(guiders):
    """Core BlockSparseAttention patch objects on these guiders' models, found through
    the ON_CLEANUP callback it registers under 'block_sparse_attention' (the lambda
    holds the patch). Empty when no guider carries one."""
    found = {}
    for g in guiders:
        callbacks = getattr(getattr(g, "model_patcher", None), "callbacks", None) or {}
        for by_key in callbacks.values():
            for cb in (by_key or {}).get("block_sparse_attention", []):
                for cell in getattr(cb, "__closure__", None) or ():
                    obj = cell.cell_contents
                    if hasattr(obj, "min_tokens") and hasattr(obj, "dense_reason"):
                        found[id(obj)] = obj
    return list(found.values())


@contextlib.contextmanager
def _dense_attention(patches):
    """Run these sparse-attention patches dense for the duration: `dense_reason` sends
    every call under `min_tokens` to dense attention, whatever its sigma."""
    saved = [(p, p.min_tokens) for p in patches]
    for p in patches:
        p.min_tokens = float("inf")
    try:
        yield
    finally:
        for p, value in saved:
            p.min_tokens = value


def _sparse_decision(guiders, windowed, px_frames, usable):
    """(patches to run dense, why) for a pass: [] and None when it keeps sparse
    attention or the model has none. `usable` None = read it now."""
    patches = _sparse_patches(guiders)
    if not patches:
        return [], None
    if windowed:
        return patches, "sparse attention off: it breaks windows after the first (MPI-1866)"
    if usable is None:
        usable = usable_vram(guiders[0].model_patcher.load_device)[0]
    if not sparse_attention_fits(px_frames, usable):
        need = px_frames * SPARSE_BYTES_PER_PX_FRAME / GIB
        return patches, (f"sparse attention off: its {need:.1f} GiB workspace is over "
                         f"{SPARSE_SHARE:.0%} of {usable / GIB:.1f} GiB usable")
    return [], None


def plan_windows(total, window, overlap, grid=1):
    """Cover [0, total) with windows of AT MOST `window` frames, overlapping.

    `window` is a CEILING, not a target: it is the largest the card was measured
    against, so once the pass count is fixed the windows shrink to the smallest
    legal size that still covers. Same number of passes, fewer tokens in each.

    `grid` is the model's temporal quantum, and it is not cosmetic. H3 patchifies
    time as a 2-frame causal head plus blocks of 5, so a legal latent length is
    5k+2 and a legal cut point is a multiple of 5. A window of 21 ends 4 frames
    into a block; the trailing partial block is padded and decodes BLACK, which
    reads as a blend artefact rather than as an illegal length. 27 (5*5+2) has no
    partial block and is clean. `grid=1` means the model has no such constraint
    and reduces this to plain fixed-size windows.

    The grid beats the ceiling when the two disagree: the smallest tileable window
    is one whole block plus the head (7 for H3), so a ceiling under that is raised
    to it rather than honoured off-grid. An over-ceiling window risks an OOM; an
    off-grid one is guaranteed black frames. The log line reports both numbers.

    The last window is pulled back to full width rather than left short, so every
    window is the same size the card was measured against.
    """
    phase = total % grid  # 2 for a well-formed H3 clip; 0 when grid is 1
    floor = grid + phase  # one whole block plus the head: the smallest tileable

    def snap(n):
        """Largest legal window length <= n."""
        return max(floor, ((n - phase) // grid) * grid + phase)

    def step_for(w):
        """Stride for windows of `w`. Kept a multiple of `grid` so every window
        STARTS on a legal cut point too, and never wider than `w` so no frame is
        skipped. Rounding down only ever buys more overlap than was asked for."""
        return max(grid, ((w - overlap) // grid) * grid)

    window = snap(window)
    if window >= total:
        return [(0, total)]

    step = step_for(window)
    passes = 1 + -(-(total - window) // step)

    for candidate in range(floor, window + 1, grid):
        candidate_step = step_for(candidate)
        if candidate + (passes - 1) * candidate_step >= total:
            window, step = candidate, candidate_step
            break

    spans = []
    start = 0
    while True:
        end = min(start + window, total)
        spans.append((start, end))
        if end >= total:
            break
        start += step

    if spans[-1][1] - spans[-1][0] < window:
        spans[-1] = (max(0, total - window), total)
    return spans


def _span_progress(model_patcher, steps, windows, x0_output, disable_pbar):
    """(callback_for, pbar): one progress bar of steps * windows across every window.

    `callback_for(index)` is the sampler callback for window `index`: it offsets the
    step by the windows already done, so both the UI preview bar and the console
    tqdm climb once from 0 to the end instead of restarting per window.
    """
    total = steps * windows
    preview = latent_preview.prepare_callback(model_patcher, total, x0_output)
    pbar = None if disable_pbar else tqdm(total=total)

    def callback_for(index):
        base = index * steps

        def callback(step, x0, x, total_steps):
            preview(base + step, x0, x, total)
            if pbar is not None:
                pbar.n = base + step + 1
                pbar.refresh()
        return callback
    return callback_for, pbar


def _edge_overlaps(spans, index):
    """(lead, tail): frames this window ACTUALLY shares with each neighbour.

    Not the requested overlap. Snapping the stride to the grid buys extra shared
    frames, and ramping over the requested number instead would crossfade across
    part of the shared region and hard-cut the rest -- a narrow fade between two
    independently denoised windows is where a ghost shows up. The clip's true
    first and last frames have no neighbour and so keep full weight, or the ends
    fade toward whatever the accumulator was initialised with.
    """
    start, end = spans[index]
    n = end - start
    lead = spans[index - 1][1] - start if index > 0 else 0
    tail = end - spans[index + 1][0] if index + 1 < len(spans) else 0
    return max(0, min(lead, n)), max(0, min(tail, n))


def _blend_weights(spans, index, device, dtype):
    """Linear ramp in, flat, linear ramp out -- over the real shared regions."""
    start, end = spans[index]
    w = torch.ones(end - start, device=device, dtype=dtype)
    lead, tail = _edge_overlaps(spans, index)
    if lead > 0:
        w[:lead] = torch.arange(1, lead + 1, device=device, dtype=dtype) / (lead + 1)
    if tail > 0:
        w[-tail:] = torch.arange(tail, 0, -1, device=device, dtype=dtype) / (tail + 1)
    return w


def _commit_weights(spans, index, device, dtype):
    """1 where this window is the EARLIEST to cover a frame, else 0.

    Every frame then has exactly one owner, so a crossing carries the earlier
    window's picture instead of an average of two different ones. Ends only grow
    along the spans, so the previous window's end is the furthest any earlier one
    reaches.
    """
    start, end = spans[index]
    w = torch.ones(end - start, device=device, dtype=dtype)
    lead, _ = _edge_overlaps(spans, index)
    w[:lead] = 0
    return w


def _split_av(samples):
    """(video, rest) for a joint AV latent, (tensor, None) for a plain one.

    H3 and LTXV carry video+audio as a `NestedTensor` of two differently-shaped
    tensors, which is why the video cannot simply be sliced in place.
    """
    if getattr(samples, "is_nested", False):
        parts = samples.unbind()
        return parts[0], parts[1:]
    return samples, None


def _rejoin_av(video, rest):
    if rest is None:
        return video
    return NestedTensor([video] + list(rest))


def _appended_guides(guider):
    """True when the conditioning carries LTXV guide frames (`keyframe_idxs`).

    LTXVAddGuide (first / last frame) and LTXAddVideoICLoRAGuide (a reference
    video) APPEND their encoded frames to the END of the video latent and record
    their positions in the conditioning. A time window is then not a slice of the
    clip: the last window would hold the guides as if they were frames, and every
    other window would be read with guide positions that are not in it. Placing
    each guide into the windows it belongs to is not built, so such a latent is
    sampled in one pass, as it was before this node.
    """
    for conds in (getattr(guider, "original_conds", None) or {}).values():
        for c in conds or []:
            k = c.get("keyframe_idxs") if isinstance(c, dict) else None
            if k is not None and k.shape[2] > 0:
                return True
    return False


LOOP_SINGLE_PASS = "the model is a seamless loop (Mpi Video Loop), which wraps the whole clip"


def _looped(guider):
    """True when the model carries MpiVideoLoop (loop.py). The loop wraps the WHOLE clip's end onto
    its start at every step; a window is not the clip, and would be wrapped onto itself. Sampled in
    one pass."""
    mp = getattr(guider, "model_patcher", None)
    opts = getattr(mp, "model_options", None) or {}
    return bool(opts.get("transformer_options", {}).get("mpi_video_loop"))


def _audio_span(start, end, total, grid, ratio, ref_len, causal=False):
    """Audio token span [a0, a1) matching the video latent window [start, end).

    Audio is NOT a global stream the model reads whole -- it is indexed in time
    against the video. `MiniMaxH3AV.fix_empty_latent` sizes it
    `round(frame_count * 5/3)`, so an audio token has a frame it belongs to, and
    a window handed the WHOLE track is a window whose mouth is reading the wrong
    moment. On a 124-frame clip planned as [(0,22),(15,37)] that is a ~2 s offset
    in the second window, and it shows up as a mouth that sticks at the seam.

    The rate is derived from the tensors rather than hardcoded as 5/3, so a model
    with a different packing (or a future H3 revision) needs no change here.
    Length is computed as the model would for a clip of this many frames and then
    placed at the window's offset, so the slice is exactly the size a standalone
    render of that window would have produced -- one frame short and the packed
    layout no longer describes the tensor it was built for.
    """
    frames_total = latent_to_frames(total, grid, ratio, causal)
    if frames_total <= 0 or ref_len <= 0:
        return 0, ref_len
    rate = ref_len / frames_total
    f0 = latent_to_frames(start, grid, ratio, causal)
    want = round((latent_to_frames(end, grid, ratio, causal) - f0) * rate)
    want = max(1, min(want, ref_len))
    a0 = round(f0 * rate)
    a1 = min(a0 + want, ref_len)
    return a1 - want, a1


def _audio_time_dim(latent_format):
    """Axis the audio of a joint AV latent runs along in time.

    H3 keeps time LAST. LTXV's audio latent is (batch, channels, time, frequency
    bins) -- `LTXVEmptyLatentAudio` -- so time is dim 2 and the last dim is the
    16 frequency bins: slicing that one would cut the spectrum, not the clip.
    """
    return 2 if _is_ltxv(latent_format) else -1


def _is_ltxv(latent_format):
    import comfy.latent_formats  # type: ignore
    return isinstance(latent_format, comfy.latent_formats.LTXV)


@contextlib.contextmanager
def _window_positions(guider, start):
    """Give a window that starts past latent 0 the clip's real frame times.

    LTX 2.3/2.5 ship `causal_temporal_positioning` on: latent j is read at frames
    [8j-7, 8j+1], because latent 0 holds ONE frame. A window cut at latent s>0
    re-numbers from 0, so the model read its latent j at 8j-7 where it really is
    8j frames after the window's first frame: the picture sat 7 frames (0.29 s)
    ahead of the audio slice it cross-attends to. Mouths came out of sync, and
    the windows disagreed in every overlap (Cubric Studio MPI-1450, talking-people
    test: ghosting + failed lip-sync). A window whose first latent is not the
    clip's first frame holds 8 frames in EVERY latent, which is exactly the
    non-causal layout, so it is sampled with the flag off. Window 0 keeps it.
    """
    dm = getattr(getattr(guider.model_patcher, "model", None), "diffusion_model", None)
    flip = start > 0 and getattr(dm, "causal_temporal_positioning", False)
    if flip:
        dm.causal_temporal_positioning = False
    try:
        yield
    finally:
        if flip:
            dm.causal_temporal_positioning = True


@contextlib.contextmanager
def _window_keyframes(guider, start, end, total, audio_span):
    """Give a window only the MiniMax H3 keyframes inside it, at the window's own frames.

    H3 anchors (`minimax_keyframes`: first/last frame, MiniMaxH3AddGuide,
    MpiH3AddGuides) ride in the conditioning at the WHOLE clip's frame numbers.
    A window is sampled as a clip of its own, so handed them unchanged every
    window anchored every key at the clip's frame index: a key at frame 200 sat
    at frame 200 of a 124-frame window, and an i2v first frame re-pinned the
    start of every window (Cubric Studio MPI-1191). `window_keyframes` keeps the
    ones inside the window and moves them onto its timeline; a window holding
    none loses the key, so the model sees no keyframe rows at all.
    """
    swapped = []
    for name, conds in (getattr(guider, "original_conds", None) or {}).items():
        if any(isinstance(c, dict) and c.get("minimax_keyframes") for c in conds or []):
            swapped.append((name, conds))
            new = []
            for c in conds:
                if isinstance(c, dict) and c.get("minimax_keyframes"):
                    c = dict(c)
                    kept = window_keyframes(c.pop("minimax_keyframes"), start, end, total, audio_span)
                    if kept:
                        c["minimax_keyframes"] = kept
                new.append(c)
            guider.original_conds[name] = new
    try:
        yield
    finally:
        for name, conds in swapped:
            guider.original_conds[name] = conds


def _window_caches(guiders):
    """One EasyCache (or LazyCache) state per window, kept from step to step.

    The step-fused loop calls `guider.sample` once per window per step, and
    EasyCache's OUTER_SAMPLE wrapper clones a fresh holder and resets it on every
    call, so it never saw a second step and skipped nothing: a windowed 25-step
    pass ran every step dense (Cubric Studio MPI-1721). Each window gets its own
    holder whose `clone` hands back itself and whose `reset` keeps the state, so
    the wrapper's per-call clone/reset carry it across the steps. Window shapes are
    fixed, so the holder's own shape-change reset is never needed. `_end_caches`
    clears them when the run ends. None for a guider with no cache patched on.
    """
    caches = []
    for g in guiders:
        base = (getattr(g, "model_options", None) or {}).get("transformer_options", {}).get("easycache")
        if base is None:
            caches.append(None)
            continue
        holder = base.clone()
        holder.clone = lambda h=holder: h
        holder.reset = lambda h=holder: h
        caches.append(holder)
    return caches


def _end_caches(caches):
    """Each window's skipped-step count, then the holders' real reset (frees the cached diffs)."""
    skipped = [None if h is None else h.total_steps_skipped for h in caches]
    for h in caches:
        if h is not None:
            type(h).reset(h)
    return skipped


@contextlib.contextmanager
def _window_cache(guider, holder):
    """Hand this window's own cache holder to one `guider.sample` call."""
    if holder is None:
        yield
        return
    import comfy.model_patcher  # type: ignore  # here: the CPU tests stub `comfy` without it
    orig = guider.model_options
    opts = comfy.model_patcher.create_model_options_clone(orig)
    opts["transformer_options"]["easycache"] = holder
    guider.model_options = opts
    try:
        yield
    finally:
        guider.model_options = orig


def _res_multistep_step(model, x, sigmas, extra_args, history):
    """One step of core's res_multistep (eta 0, the `res_multistep` sampler), history kept by the caller.

    The step-fused loop hands the sampler one sigma pair at a time, so core's
    res_multistep never had an `old_denoised` and ran every step as Euler. Here a
    window's previous prediction and sigma ride in `history` from one step to the
    next, the same second-order update core makes inside one call (MPI-1721).
    """
    sigma, sigma_next = sigmas[0], sigmas[1]
    denoised = model(x, sigma * x.new_ones([x.shape[0]]), **extra_args)
    old = history.get("denoised")
    if sigma_next == 0 or old is None:
        x = x + (x - denoised) / sigma * (sigma_next - sigma)
    else:
        t_fn = lambda s: s.log().neg()  # noqa: E731
        t, t_next, t_prev = t_fn(sigma), t_fn(sigma_next), t_fn(history["sigma"])
        h = t_next - t
        c2 = (t_prev - t) / h
        phi1 = torch.expm1(-h) / -h
        phi2 = (phi1 - 1.0) / -h
        b1 = torch.nan_to_num(phi1 - phi2 / c2, nan=0.0)
        b2 = torch.nan_to_num(phi2 / c2, nan=0.0)
        x = (-h).exp() * x + h * (b1 * denoised + b2 * old.to(denoised.device))
    history["denoised"] = denoised
    history["sigma"] = sigma
    return x


def _slice_rest(rest, a0, a1, ref_len, dim=-1):
    """Slice the audio side of an AV latent along its time axis `dim`.

    Only tensors whose time axis matches the reference length are touched;
    anything else in the nested tuple is passed through, so a model carrying a
    non-temporal extra stream is unaffected rather than silently mangled.
    """
    if rest is None:
        return None
    return tuple(t.narrow(dim, a0, a1 - a0)
                 if t.ndim > max(dim, -dim - 1) and t.shape[dim] == ref_len else t
                 for t in rest)


class MpiWindowedSampler:
    """SamplerCustomAdvanced, run over overlapping temporal windows."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent_image": ("LATENT",),
                "window_frames": ("INT", {
                    "default": 0, "min": 0, "max": 100000,
                    "tooltip": "CEILING on the VIDEO frames refined at once, not a "
                               "target. 0 = AUTO: sized from the engine GPU's usable "
                               "VRAM and picture size: the fastest window the card "
                               "holds, from MiniMax H3 measurements. Otherwise "
                               "this is the number you discover by hitting an "
                               "OOM: if 124 frames dies and 90 survives, put 90 here. "
                               "Windows are then shrunk to the smallest legal size "
                               "that still covers the clip in the same number of "
                               "passes, so a generous ceiling costs nothing and a low "
                               "one costs passes. A clip at or under this length takes "
                               "the plain single-pass path.",
                }),
                "overlap_frames": ("INT", {
                    "default": 17, "min": 0, "max": 100000,
                    "tooltip": "MINIMUM VIDEO frames neighbouring windows share and "
                               "cross-fade. Costs compute on every seam. 17 is one "
                               "whole block for H3. Snapping to the grid can only ever "
                               "hand you more than you ask for, never less.",
                }),
                "frame_grid": ("INT", {
                    "default": 5, "min": 1, "max": 64,
                    "tooltip": "ADVANCED - the model's temporal quantum, in LATENT "
                               "frames. Leave it at 5 for MiniMax H3, which packs time "
                               "as a 2-frame causal head plus blocks of 5; a window "
                               "off that grid ends in a padded part-block that decodes "
                               "BLACK. Set 1 for LTXV (cuts anywhere; the node reads "
                               "its 8-frames-per-latent layout from the model, so the "
                               "widgets above stay in video frames). For any other "
                               "model, 1 gives plain fixed-size windows and the two "
                               "widgets above count latent frames instead.",
                }),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("output", "denoised_output", "info")
    CATEGORY = "MpiNodes/Sampling"
    DESCRIPTION = (
        "SamplerCustomAdvanced that samples the latent in "
        "overlapping temporal windows and cross-fades them, so a clip too long to "
        "sample in one pass still fits. Intended for a REFINE pass over an already "
        "coherent latent, not for first-pass generation. Audio in a joint AV latent "
        "is passed through untouched. Falls back to a single ordinary sample when "
        "the clip already fits, so short clips are unchanged. Both frame widgets are "
        "in VIDEO frames, the unit an OOM is actually measured in, and the info "
        "output reports what was planned."
    )
    FUNCTION = "doit"

    def doit(self, noise, guider, sampler, sigmas, latent_image, window_frames,
             overlap_frames, frame_grid=5):
        latent = latent_image.copy()
        samples = comfy.sample.fix_empty_latent_channels(
            guider.model_patcher,
            latent_image["samples"],
            latent_image.get("downscale_ratio_spacial", None),
            latent_image.get("downscale_ratio_temporal", None),
        )
        latent["samples"] = samples

        video, audio = _split_av(samples)
        total = video.shape[2]

        grid = max(1, frame_grid)
        # The model itself says how many video frames a latent frame carries, so
        # the widgets can be in the unit an OOM is actually measured in without
        # asking the user for a second number.
        latent_format = getattr(guider.model_patcher.model, "latent_format", None)
        ratio = getattr(latent_format, "temporal_downscale_ratio", 1)
        causal = _is_ltxv(latent_format)
        audio_dim = _audio_time_dim(latent_format)
        # Reference length for the audio slice: every stream measured against the
        # first one, so a mismatched extra tensor is passed through untouched.
        audio_len = audio[0].shape[audio_dim] if audio else 0

        def frames(t):
            return latent_to_frames(t, grid, ratio, causal)

        spatial = getattr(latent_format, "spacial_downscale_ratio", 8)
        area = video.shape[-1] * video.shape[-2] * spatial * spatial
        ceiling, source, usable = window_frames, "set on the widget", None
        if window_frames <= 0:
            usable, vram = usable_vram(guider.model_patcher.load_device)
            refs = 0 if causal else h3_ref_px_frames(
                guider, latent_to_frames(total, grid, ratio, causal) / max(1, total), spatial)
            ceiling = auto_window_frames(area, usable, overlap_frames, ltxv=causal, ref_px_frames=refs)
            source = f"auto: {vram} at {area} px" + (f", less {refs / 1e6:.0f} M px-frames of references" if refs else "")
        window = max(1, frames_to_latent(ceiling, grid, ratio, total, causal))
        overlap = frames_to_latent(overlap_frames, grid, ratio, max(0, window - 1), causal)

        guides = _appended_guides(guider)
        looped = _looped(guider)
        spans = [(0, total)] if guides or looped else plan_windows(total, window, overlap, grid)
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
        dense, dense_why = _sparse_decision([guider], len(spans) > 1, frames(total) * area, usable)

        # One noise field for the whole clip, sliced per window. Generating noise
        # per window instead would hand the two sides of a seam different noise,
        # so the cross-fade would be averaging two genuinely different denoisings
        # rather than two near-identical ones.
        full_noise = noise.generate_noise(latent)
        noise_video, noise_rest = _split_av(full_noise)

        if len(spans) == 1:
            info = (f"single pass: {total} latent frames ({frames(total)} video), "
                    + (LOOP_SINGLE_PASS if looped else
                       "LTXV guide frames (first / last frame or a reference video) are "
                       "appended to this latent, and windows would cut them off"
                       if guides else
                       f"at or under the {ceiling}-frame ceiling ({source})")
                    + ", so nothing was windowed"
                    + (f"; {dense_why}" if dense_why else ""))
            print(f"[MpiWindowedSampler] {info}")
            with _dense_attention(dense):
                out, out_denoised = self._sample_once(
                    guider, sampler, sigmas, latent, full_noise, noise.seed, disable_pbar)
            return (out, out_denoised, info)

        # Every window is grid-aligned and equal length, so one conversion
        # describes all of them.
        planned = spans[0][1] - spans[0][0]
        shared = spans[0][1] - spans[1][0]
        info = (
            f"{len(spans)} windows of {frames(planned)} video "
            f"frames ({planned} latent), sharing "
            f"{frames(shared)} video frames ({shared} latent). "
            f"Clip is {frames(total)} video frames ({total} "
            f"latent). Ceiling {ceiling} frames ({source}), "
            f"{overlap_frames} frames of overlap asked; grid {grid}, "
            f"{ratio} video frames per latent frame. spans={spans}"
            + (f"; {dense_why}" if dense_why else ""))
        print(f"[MpiWindowedSampler] {info}")

        out_full = torch.zeros_like(video)
        weight_shape = [1] * video.ndim
        weight_shape[2] = -1
        weight_full = torch.zeros(
            [1, 1, total] + [1] * (video.ndim - 3),
            device=video.device, dtype=torch.float32)
        # `denoised_output` is a real output some graphs consume (ltx_i2v_t2v wires
        # it), so x0 is accumulated through the same weights rather than aliased to
        # `output` -- an aliased second output is valid-looking and quietly wrong.
        x0_full = None

        # ONE progress bar for the whole refine, not one per window. A host that
        # counts bars as stages (Cubric Studio reads stdout tqdm locally and the WS
        # progress event on a Pod) saw every window as a new stage, and since the
        # window count is decided here at runtime it could never be predicted --
        # the status bar climbed 2/2 -> 3/3 -> 4/4, each reading as the last step.
        x0_output = {}
        callback, pbar = _span_progress(guider.model_patcher, sigmas.shape[-1] - 1,
                                        len(spans), x0_output, disable_pbar)

        for index, (start, end) in enumerate(spans):
            seg_latent = latent.copy()
            seg_video = video[:, :, start:end]
            # The audio travels with its OWN window, not whole. It is conditioning
            # here, not output -- the refined audio is discarded below and the
            # original restored -- but handing the model the entire track against a
            # sliced video misaligns every frame after the first window by that
            # window's offset, and lip-sync is exactly that alignment.
            a0, a1 = _audio_span(start, end, total, grid, ratio, audio_len, causal)
            seg_latent["samples"] = _rejoin_av(
                seg_video, _slice_rest(audio, a0, a1, audio_len, audio_dim))

            mask = latent.get("noise_mask", None)
            if mask is not None:
                seg_latent["noise_mask"] = self._slice_mask(
                    mask, start, end, total, (a0, a1, audio_len, audio_dim))

            seg_noise = _rejoin_av(noise_video[:, :, start:end],
                                   _slice_rest(noise_rest, a0, a1, audio_len, audio_dim))

            x0_output.clear()
            print(f"[MpiWindowedSampler] window {index + 1}/{len(spans)} "
                  f"latent frames {start}-{end}")

            # The model deliberately stays loaded across windows: unloading here
            # would re-stream the whole DiT over PCIe once per window, which costs
            # far more than the sampling it protects. The sampler's own tqdm is off:
            # `pbar` above is the one bar.
            with _window_positions(guider, start), \
                    _window_keyframes(guider, start, end, total, (a0, a1)), \
                    _dense_attention(dense):
                result = guider.sample(
                    seg_noise, seg_latent["samples"], sampler, sigmas,
                    denoise_mask=seg_latent.get("noise_mask", None),
                    callback=callback(index), disable_pbar=True, seed=noise.seed)
            result = result.to(comfy.model_management.intermediate_device())

            seg_out, _ = _split_av(result)
            w = _blend_weights(spans, index, out_full.device, out_full.dtype)
            out_full[:, :, start:end] += seg_out.to(out_full.device) * w.view(weight_shape)
            weight_full[:, :, start:end] += w.view(weight_shape).to(torch.float32)

            seg_x0 = self._extract_x0(x0_output, result)
            if seg_x0 is not None:
                if x0_full is None:
                    x0_full = torch.zeros_like(out_full)
                x0_full[:, :, start:end] += seg_x0.to(x0_full.device) * w.view(weight_shape)

        if pbar is not None:
            pbar.close()
        weight_full = weight_full.clamp(min=1e-8)
        out_full = out_full / weight_full.to(out_full.dtype)
        if x0_full is not None:
            x0_full = x0_full / weight_full.to(x0_full.dtype)

        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        # Audio is the ORIGINAL stream, not any window's refined copy: the refine
        # exists to add spatial detail, and stitching audio across seams would put
        # a discontinuity in the one channel a listener notices immediately.
        out["samples"] = _rejoin_av(out_full, audio)

        if x0_full is None:
            return (out, out, info)

        # process_latent_out is affine, so running it once on the blended x0 is the
        # same as blending per-window results -- and keeps one call, as core does.
        out_denoised = latent.copy()
        out_denoised.pop("downscale_ratio_spacial", None)
        out_denoised.pop("downscale_ratio_temporal", None)
        out_denoised["samples"] = _rejoin_av(
            guider.model_patcher.model.process_latent_out(x0_full.cpu()), audio)
        return (out, out_denoised, info)

    @staticmethod
    def _extract_x0(x0_output, result):
        """The window's denoised prediction, unpacked to match `result`'s shape.

        The callback may hand back a flat packed tensor even when the latent is a
        nested AV pair, which is what core's own unpack guards against.
        """
        x0 = x0_output.get("x0", None)
        if x0 is None:
            return None
        if getattr(result, "is_nested", False) and not getattr(x0, "is_nested", False):
            shapes = [t.shape for t in result.unbind()]
            x0 = NestedTensor(comfy.utils.unpack_latents(x0, shapes))
        head, _ = _split_av(x0)
        return head

    @staticmethod
    def _slice_mask(mask, start, end, total, audio_span=None):
        """Slice a noise mask alongside its latent, when it is shaped to match.

        A joint AV mask is nested like its latent (LTXVConcatAVLatent builds one
        whenever either half is masked, e.g. LTXVImgToVideoInplace's pinned first
        frame), so its audio half is cut to the same span as the audio, or the
        model gets a mask longer than the window it masks.
        """
        if getattr(mask, "is_nested", False):
            parts = mask.unbind()
            head = parts[0]
            rest = list(parts[1:])
            if audio_span is not None:
                rest = list(_slice_rest(rest, *audio_span))
            if head.ndim >= 3 and head.shape[2] == total:
                head = head[:, :, start:end]
            return NestedTensor([head] + rest)
        if mask.ndim >= 3 and mask.shape[2] == total:
            return mask[:, :, start:end]
        return mask

    @classmethod
    def _sample_once(cls, guider, sampler, sigmas, latent, seed_noise, seed, disable_pbar):
        """The clip already fits: behave exactly like SamplerCustomAdvanced."""
        x0_output = {}
        callback = latent_preview.prepare_callback(
            guider.model_patcher, sigmas.shape[-1] - 1, x0_output)
        samples = guider.sample(
            seed_noise, latent["samples"], sampler, sigmas,
            denoise_mask=latent.get("noise_mask", None),
            callback=callback, disable_pbar=disable_pbar, seed=seed)
        samples = samples.to(comfy.model_management.intermediate_device())

        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out["samples"] = samples

        x0 = x0_output.get("x0", None)
        if x0 is None:
            return (out, out)
        if getattr(samples, "is_nested", False) and not getattr(x0, "is_nested", False):
            shapes = [t.shape for t in samples.unbind()]
            x0 = NestedTensor(comfy.utils.unpack_latents(x0, shapes))
        out_denoised = out.copy()
        out_denoised["samples"] = guider.model_patcher.model.process_latent_out(x0.cpu())
        return (out, out_denoised)


class _StartedSampler(comfy.samplers.KSAMPLER):
    """The stock sampler, started from a given state instead of fresh noise.

    `start` is the packed, model-space x at `sigmas[0]`; None = the normal
    noise_scaling start. The model-space result is kept in `result`, because
    what `guider.sample` returns has already been through process_latent_out.
    """

    def __init__(self, base, start, step_noise, history=None):
        options = dict(base.extra_options)
        # res_multistep reads the previous step's prediction; a one-step call has none, so the
        # window's own `history` (kept by the caller across steps) stands in for it.
        is_res = getattr(base.sampler_function, "__name__", "") == "sample_res_multistep"
        self.history = history if is_res else None
        # A sampler that adds fresh noise each step (lcm, the ancestrals) would draw it per
        # window, so two windows would add DIFFERENT noise to the frames they share and the
        # blend would average it toward zero: a washed-out overlap. Hand every window its
        # slice of one clip-wide draw instead.
        if "noise_sampler" in inspect.signature(base.sampler_function).parameters:
            options["noise_sampler"] = lambda sigma, sigma_next: step_noise.to(sigma.device)
        super().__init__(base.sampler_function, options, base.inpaint_options)
        self.start = start
        self.result = None

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None,
               denoise_mask=None, disable_pbar=False):
        extra_args["denoise_mask"] = denoise_mask
        model_k = comfy.samplers.KSamplerX0Inpaint(model_wrap, sigmas)
        model_k.latent_image = latent_image
        model_k.noise = noise
        model_sampling = model_wrap.inner_model.model_sampling
        x = self.start
        if x is None:
            x = model_sampling.noise_scaling(sigmas[0], noise, latent_image,
                                             self.max_denoise(model_wrap, sigmas))
        if self.history is not None:
            x = _res_multistep_step(model_k, x.to(noise.device, noise.dtype), sigmas,
                                    extra_args, self.history)
        else:
            x = self.sampler_function(model_k, x.to(noise.device, noise.dtype), sigmas,
                                      extra_args=extra_args, callback=None, disable=True,
                                      **self.extra_options)
        self.result = x
        return model_sampling.inverse_noise_scaling(sigmas[-1], x)


def _time_view(w, ndim, dim):
    shape = [1] * ndim
    shape[dim] = -1
    return w.view(shape)


class MpiStepWindowedSampler(MpiWindowedSampler):
    """MpiWindowedSampler that fuses the windows after EVERY step, not at the end.

    MpiWindowedSampler runs each window through all its steps alone and
    cross-fades the finished windows, so two windows started from noise invent two
    different videos: it can only refine a latent whose content is already fixed.
    Here every window takes ONE step, the overlaps are blended, and the next step
    starts from the blended state (MultiDiffusion, along time). The windows agree at
    every noise level, so a clip can be GENERATED from noise one window of VRAM at a
    time. Each window still goes through `guider.sample`, so H3 builds its packed
    layout, references and masks for that window's own shape, exactly as the
    refine sampler does. Audio in a joint AV latent is generated and blended the
    same way, sliced in time with its video. Cost: steps x windows model calls.
    """

    DESCRIPTION = (
        "Generates a clip in overlapping temporal windows, blending the windows "
        "after every sampling step so they settle on one video. Works from pure "
        "noise (first-pass generation), unlike Mpi Windowed Sampler, which is a "
        "refine. Video and audio are both windowed. Needs a stateless sampler "
        "(euler). A clip that fits one window samples in a single ordinary pass. "
        "Optional window_guider_N gives window N its own guider (its own slice of "
        "the prompt); an unwired one uses the main guider."
    )

    WINDOW_GUIDERS = 8

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        types["optional"] = {
            f"window_guider_{i}": ("GUIDER", {
                "tooltip": f"Guider for window {i} only (counted from the start of the "
                           "clip), so that window hears its own slice of the prompt. "
                           "Unwired = the main guider. Must wrap the same model. "
                           "Ignored on the single-pass path.",
            })
            for i in range(1, cls.WINDOW_GUIDERS + 1)
        }
        types["optional"]["commit_steps"] = ("INT", {
            "default": 0, "min": 0, "max": 1000,
            "tooltip": "For the first N steps each overlap takes the EARLIER window's "
                       "prediction only (no cross-fade), so the layout is set by one "
                       "window; the later window joins on the remaining detail steps. "
                       "0 = cross-fade on every step.",
        })
        return types

    def doit(self, noise, guider, sampler, sigmas, latent_image, window_frames,
             overlap_frames, frame_grid=5, commit_steps=0, **window_guiders):
        if not isinstance(sampler, comfy.samplers.KSAMPLER):
            raise ValueError("Mpi Step Windowed Sampler needs a KSampler sampler (KSamplerSelect).")
        latent = latent_image.copy()
        samples = comfy.sample.fix_empty_latent_channels(
            guider.model_patcher,
            latent_image["samples"],
            latent_image.get("downscale_ratio_spacial", None),
            latent_image.get("downscale_ratio_temporal", None),
        )
        latent["samples"] = samples

        video, audio = _split_av(samples)
        total = video.shape[2]
        grid = max(1, frame_grid)
        latent_format = getattr(guider.model_patcher.model, "latent_format", None)
        ratio = getattr(latent_format, "temporal_downscale_ratio", 1)
        # The LTXV facts MpiWindowedSampler.doit reads: causal frame count, audio
        # time on dim 2, guide frames appended after the clip.
        causal = _is_ltxv(latent_format)
        audio_dim = _audio_time_dim(latent_format)
        audio_len = audio[0].shape[audio_dim] if audio else 0
        spatial = getattr(latent_format, "spacial_downscale_ratio", 8)
        area = video.shape[-1] * video.shape[-2] * spatial * spatial
        ceiling, source, usable = window_frames, "set on the widget", None
        if window_frames <= 0:
            usable, vram = usable_vram(guider.model_patcher.load_device)
            refs = 0 if causal else h3_ref_px_frames(
                guider, latent_to_frames(total, grid, ratio, causal) / max(1, total), spatial)
            ceiling = auto_window_frames(area, usable, overlap_frames, ltxv=causal, ref_px_frames=refs)
            source = f"auto: {vram} at {area} px" + (f", less {refs / 1e6:.0f} M px-frames of references" if refs else "")
        window = max(1, frames_to_latent(ceiling, grid, ratio, total, causal))
        overlap = frames_to_latent(overlap_frames, grid, ratio, max(0, window - 1), causal)
        spans = ([(0, total)] if _appended_guides(guider) or _looped(guider)
                 else plan_windows(total, window, overlap, grid))
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

        full_noise = noise.generate_noise(latent)
        if len(spans) == 1:
            dense, dense_why = _sparse_decision(
                [guider], False, latent_to_frames(total, grid, ratio, causal) * area, usable)
            info = (f"single pass: {total} latent frames "
                    f"({latent_to_frames(total, grid, ratio, causal)} video), "
                    + (LOOP_SINGLE_PASS if _looped(guider) else
                       f"at or under the {ceiling}-frame ceiling ({source})")
                    + ", so nothing was windowed"
                    + (f"; {dense_why}" if dense_why else ""))
            print(f"[MpiStepWindowedSampler] {info}")
            with _dense_attention(dense):
                out, out_denoised = self._sample_once(
                    guider, sampler, sigmas, latent, full_noise, noise.seed, disable_pbar)
            return (out, out_denoised, info)

        guiders = [window_guiders.get(f"window_guider_{i + 1}") or guider
                   for i in range(len(spans))]
        for i, g in enumerate(guiders):
            if g.model_patcher.model is not guider.model_patcher.model:
                raise ValueError(f"Mpi Step Windowed Sampler: window_guider_{i + 1} wraps a "
                                 "different model than the main guider.")
        dense, dense_why = _sparse_decision([guider] + guiders, True, 0, usable)
        unused = [k for k, v in window_guiders.items() if v is not None
                  and int(k.rsplit("_", 1)[1]) > len(spans)]
        noise_video, noise_rest = _split_av(full_noise)
        audio_spans = [_audio_span(s, e, total, grid, ratio, audio_len, causal)
                       for s, e in spans]
        mask = latent.get("noise_mask", None)
        steps = sigmas.shape[-1] - 1
        info = (f"{len(spans)} windows fused every step over {steps} steps "
                f"({steps * len(spans)} window passes). Clip is "
                f"{latent_to_frames(total, grid, ratio, causal)} video frames ({total} latent). "
                f"Ceiling {ceiling} frames ({source}), {overlap_frames} frames of "
                f"overlap asked. spans={spans} audio={audio_spans}. "
                f"Own guider on windows {[i + 1 for i, g in enumerate(guiders) if g is not guider] or 'none'}. "
                f"Earlier window owns each overlap for the first {min(commit_steps, steps)} steps"
                + (f"; ignored (no such window): {unused}" if unused else "")
                + (f"; {dense_why}" if dense_why else ""))
        print(f"[MpiStepWindowedSampler] {info}")

        # Every stream as [video, *audio], time on dim 2 for video and audio_dim for audio.
        streams = [video] + (list(audio) if audio else [])
        dims = [2] + [audio_dim] * (len(streams) - 1)
        span_of = [list(spans)] + [audio_spans] * (len(streams) - 1)

        pbar = comfy.utils.ProgressBar(steps * len(spans))
        bar = None if disable_pbar else tqdm(total=steps * len(spans))
        state = None      # model-space x for the whole clip at the current sigma, per stream
        returned = None   # the same, as guider.sample hands it back (process_latent_out)
        caches = _window_caches(guiders)  # EasyCache state per window, across steps
        histories = [{} for _ in spans]   # res_multistep state per window, across steps
        for step in range(steps):
            g = torch.Generator().manual_seed(noise.seed + 1 + step)
            step_noise = [torch.randn(s.shape, generator=g) for s in streams]
            acc = [torch.zeros(s.shape, dtype=torch.float32) for s in streams]
            out_acc = [torch.zeros(s.shape, dtype=torch.float32) for s in streams]
            acc_w = [torch.zeros(s.shape[d], dtype=torch.float32) for s, d in zip(streams, dims)]
            for index, (start, end) in enumerate(spans):
                a0, a1 = audio_spans[index]
                seg_samples = _rejoin_av(video[:, :, start:end],
                                         _slice_rest(audio, a0, a1, audio_len, audio_dim))
                seg_noise = _rejoin_av(noise_video[:, :, start:end],
                                       _slice_rest(noise_rest, a0, a1, audio_len, audio_dim))
                seg_mask = None if mask is None else self._slice_mask(
                    mask, start, end, total, (a0, a1, audio_len, audio_dim))
                shapes = [t.shape for t in _split_av(seg_samples)[:1]] + \
                    [t.shape for t in (_split_av(seg_samples)[1] or [])]
                def window_of(full):
                    parts = [full[0][:, :, start:end]] + [t.narrow(audio_dim, a0, a1 - a0)
                                                         for t in full[1:]]
                    return comfy.utils.pack_latents(parts)[0] if len(parts) > 1 else parts[0]
                seg_start = None if state is None else window_of(state)
                started = _StartedSampler(sampler, seg_start, window_of(step_noise), histories[index])
                with _window_positions(guiders[index], start), \
                        _window_keyframes(guiders[index], start, end, total, (a0, a1)), \
                        _window_cache(guiders[index], caches[index]), \
                        _dense_attention(dense):
                    result = guiders[index].sample(seg_noise, seg_samples, started, sigmas[step:step + 2],
                                                   denoise_mask=seg_mask, callback=None,
                                                   disable_pbar=True, seed=noise.seed)
                model_parts = comfy.utils.unpack_latents(started.result.float().cpu(), shapes)
                head, rest = _split_av(result)
                out_parts = [head] + list(rest or [])

                for k, (m, o) in enumerate(zip(model_parts, out_parts)):
                    s0, s1 = span_of[k][index]
                    weights = _commit_weights if step < commit_steps else _blend_weights
                    w = weights(span_of[k], index, "cpu", torch.float32)
                    idx = [slice(None)] * acc[k].ndim
                    idx[dims[k]] = slice(s0, s1)
                    acc[k][tuple(idx)] += m * _time_view(w, m.ndim, dims[k])
                    out_acc[k][tuple(idx)] += o.float().cpu() * _time_view(w, m.ndim, dims[k])
                    acc_w[k][s0:s1] += w
                pbar.update(1)
                if bar is not None:
                    bar.update(1)
            norms = [_time_view(w.clamp(min=1e-8), a.ndim, d) for w, a, d in zip(acc_w, acc, dims)]
            state = [a / n for a, n in zip(acc, norms)]
            returned = [a / n for a, n in zip(out_acc, norms)]
        if bar is not None:
            bar.close()
        skipped = _end_caches(caches)
        if any(n is not None for n in skipped):
            info += f". EasyCache skipped {skipped} of {steps} steps per window"
            print(f"[MpiStepWindowedSampler] EasyCache skipped {skipped} of {steps} steps per window")
        if histories[0]:
            info += ". res_multistep kept its history per window"

        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out.pop("noise_mask", None)
        returned = [r.to(s.dtype) for r, s in zip(returned, streams)]
        out["samples"] = _rejoin_av(returned[0], returned[1:] if audio else None)
        return (out, out, info)


def plan_chain(total, window, carry, grid=1):
    """Cover [0, total) with windows of AT MOST `window` latent frames, each after
    the first starting `carry` frames before the previous one ends.

    The carry is the next window's preserved prefix, so unlike `plan_windows` the
    overlap is EXACT: H3's prefix must be 39 / 90 / 141 video frames for its 40 Hz
    audio to land on a whole step (MpiH3MaskedPrefix), and a last window pulled
    back to full width would carry more than that. Instead every window gets the
    same stride, the smallest that covers the clip in the fewest passes, and the
    last one ends at the clip's end. `carry` must keep windows legal: the same
    phase mod `grid` as `total` (12 latent = 39 frames for H3).
    """
    phase = total % grid
    floor = grid + phase
    window = max(floor, ((window - phase) // grid) * grid + phase)
    if window >= total:
        return [(0, total)]
    widest = ((window - carry) // grid) * grid
    if widest < grid:
        raise ValueError(f"a window of {window} latent frames cannot carry {carry} "
                         "and still make new frames; raise window_frames or lower carry_frames")
    passes = 1 + -(-(total - window) // widest)
    stride = -(-(-(-(total - carry) // passes)) // grid) * grid
    spans = []
    start = 0
    while start + carry < total:
        spans.append((start, min(start + stride + carry, total)))
        start += stride
    spans[-1] = (spans[-1][0], total)
    return spans


class MpiChainedWindowSampler(MpiWindowedSampler):
    """Generates a long clip as a CHAIN of windows: each window is sampled in full,
    in order, and the next one continues from the finished end of the one before.

    The step-fused sampler blends windows at every noise level, so a window past
    the first starts from an overlap that is still pure noise at the steps where a
    face and a room are decided; with nothing finished to read it invents new
    people (Cubric Studio MPI-1721: windowed H3 Extend lost both characters after
    window 1 on every run). Here window N+1's first `carry_frames` are window N's
    finished frames, written in and masked out of sampling, exactly as
    MpiH3MaskedPrefix does for an Extend: the hand-over every H3 Extend piece
    already uses, and it keeps the people (latent carry, not decoded pixels).
    Video and audio are carried together. The clip's own noise mask (an Extend's
    context, a Bridge's tail) is kept in the windows it falls in. Every window is
    an ordinary full sample, so step caches (EasyCache) and multistep samplers
    work as in one pass. Cost: the carried frames are re-read by every window.
    """

    DESCRIPTION = (
        "Generates a clip too long for one pass as a chain of windows: each window "
        "is sampled in full, in order, and the next continues from the previous "
        "one's finished last frames (a masked prefix, like an Extend). Keeps people "
        "and places across windows where blended windows lose them. Video and audio "
        "are both carried. A clip that fits one window samples in a single ordinary "
        "pass. Built for MiniMax H3: carry_frames 39 / 90 / 141 keep the audio on a "
        "whole step."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = super().INPUT_TYPES()
        required = dict(types["required"])
        required.pop("overlap_frames")
        required["carry_frames"] = ("INT", {
            "default": 39, "min": 1, "max": 100000,
            "tooltip": "VIDEO frames each window takes from the end of the one before, "
                       "finished and held, to continue from. 39 / 90 / 141 for MiniMax "
                       "H3 (whole audio steps); 39 is what every H3 Extend piece carries.",
        })
        types["required"] = required
        return types

    def doit(self, noise, guider, sampler, sigmas, latent_image, window_frames,
             carry_frames, frame_grid=5):
        latent = latent_image.copy()
        samples = comfy.sample.fix_empty_latent_channels(
            guider.model_patcher,
            latent_image["samples"],
            latent_image.get("downscale_ratio_spacial", None),
            latent_image.get("downscale_ratio_temporal", None),
        )
        latent["samples"] = samples
        video, audio = _split_av(samples)
        total = video.shape[2]
        grid = max(1, frame_grid)
        latent_format = getattr(guider.model_patcher.model, "latent_format", None)
        ratio = getattr(latent_format, "temporal_downscale_ratio", 1)
        causal = _is_ltxv(latent_format)
        audio_dim = _audio_time_dim(latent_format)
        audio_len = audio[0].shape[audio_dim] if audio else 0

        def frames(t):
            return latent_to_frames(t, grid, ratio, causal)

        spatial = getattr(latent_format, "spacial_downscale_ratio", 8)
        area = video.shape[-1] * video.shape[-2] * spatial * spatial
        ceiling, source, usable = window_frames, "set on the widget", None
        if window_frames <= 0:
            usable, vram = usable_vram(guider.model_patcher.load_device)
            ceiling = auto_window_frames(area, usable, carry_frames, ltxv=causal)
            source = f"auto: {vram} at {area} px"
        window = max(1, frames_to_latent(ceiling, grid, ratio, total, causal))
        carry = frames_to_latent(carry_frames, grid, ratio, total, causal)
        guides = _appended_guides(guider)
        looped = _looped(guider)
        spans = [(0, total)] if guides or looped else plan_chain(total, window, carry, grid)
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
        full_noise = noise.generate_noise(latent)
        dense, dense_why = _sparse_decision([guider], len(spans) > 1, frames(total) * area, usable)

        if len(spans) == 1:
            info = (f"single pass: {total} latent frames ({frames(total)} video), "
                    + (LOOP_SINGLE_PASS if looped else
                       "LTXV guide frames are appended to this latent, and windows would cut them off"
                       if guides else f"at or under the {ceiling}-frame ceiling ({source})")
                    + ", so nothing was chained"
                    + (f"; {dense_why}" if dense_why else ""))
            print(f"[MpiChainedWindowSampler] {info}")
            with _dense_attention(dense):
                out, out_denoised = self._sample_once(
                    guider, sampler, sigmas, latent, full_noise, noise.seed, disable_pbar)
            return (out, out_denoised, info)

        noise_video, noise_rest = _split_av(full_noise)
        audio_spans = [_audio_span(s, e, total, grid, ratio, audio_len, causal) for s, e in spans]
        info = (f"{len(spans)} chained windows, each carrying {frames(carry)} video frames "
                f"({carry} latent) of the one before. Clip is {frames(total)} video frames "
                f"({total} latent). Ceiling {ceiling} frames ({source}). spans={spans} "
                f"audio={audio_spans}" + (f"; {dense_why}" if dense_why else ""))
        print(f"[MpiChainedWindowSampler] {info}")

        mask = latent.get("noise_mask", None)
        out_v = torch.zeros_like(video)
        out_a = [torch.zeros_like(t) for t in audio] if audio else None
        x0_v = None
        x0_output = {}
        callback, pbar = _span_progress(guider.model_patcher, sigmas.shape[-1] - 1,
                                        len(spans), x0_output, disable_pbar)
        for index, (start, end) in enumerate(spans):
            a0, a1 = audio_spans[index]
            held = spans[index - 1][1] - start if index else 0
            held_a = audio_spans[index - 1][1] - a0 if index else 0
            seg_v = video[:, :, start:end].clone()
            seg_v[:, :, :held] = out_v[:, :, start:start + held]
            seg_a = None
            if audio:
                seg_a = [t.narrow(audio_dim, a0, a1 - a0).clone() for t in audio]
                for s, full in zip(seg_a, out_a):
                    s.narrow(audio_dim, 0, held_a).copy_(full.narrow(audio_dim, a0, held_a))
            seg_mask = self._window_mask(mask, seg_v, seg_a, start, end, total,
                                         (a0, a1, audio_len, audio_dim), held, held_a, audio_dim)
            seg_noise = _rejoin_av(noise_video[:, :, start:end],
                                   _slice_rest(noise_rest, a0, a1, audio_len, audio_dim))
            x0_output.clear()
            print(f"[MpiChainedWindowSampler] window {index + 1}/{len(spans)} latent frames "
                  f"{start}-{end}, first {held} carried")
            with _window_positions(guider, start), \
                    _window_keyframes(guider, start, end, total, (a0, a1)), \
                    _dense_attention(dense):
                result = guider.sample(
                    seg_noise, _rejoin_av(seg_v, seg_a), sampler, sigmas,
                    denoise_mask=seg_mask, callback=callback(index),
                    disable_pbar=True, seed=noise.seed)
            result = result.to(comfy.model_management.intermediate_device())
            res_v, res_a = _split_av(result)
            out_v[:, :, start + held:end] = res_v[:, :, held:].to(out_v.dtype)
            if audio:
                for full, part in zip(out_a, res_a):
                    full.narrow(audio_dim, a0 + held_a, a1 - a0 - held_a).copy_(
                        part.narrow(audio_dim, held_a, a1 - a0 - held_a))
            seg_x0 = self._extract_x0(x0_output, result)
            if seg_x0 is not None:
                if x0_v is None:
                    x0_v = out_v.clone()
                x0_v[:, :, start + held:end] = seg_x0[:, :, held:].to(x0_v.device, x0_v.dtype)
        if pbar is not None:
            pbar.close()

        out = latent.copy()
        out.pop("downscale_ratio_spacial", None)
        out.pop("downscale_ratio_temporal", None)
        out.pop("noise_mask", None)
        out["samples"] = _rejoin_av(out_v, out_a)
        if x0_v is None:
            return (out, out, info)
        out_denoised = out.copy()
        out_denoised["samples"] = _rejoin_av(
            guider.model_patcher.model.process_latent_out(x0_v.cpu()), out_a)
        return (out, out_denoised, info)

    @classmethod
    def _window_mask(cls, mask, seg_v, seg_a, start, end, total, audio_span, held, held_a, audio_dim):
        """The clip's own mask for this window, with the carried prefix held (0).

        A window with nothing carried and no clip mask needs no mask at all; once a
        prefix is held every stream needs one, so a missing half is made all-ones
        (generate) at the window's own size.
        """
        part = None if mask is None else cls._slice_mask(mask, start, end, total, audio_span)
        if part is None and not held:
            return None
        if getattr(part, "is_nested", False):
            head, *rest = [t.clone() for t in part.unbind()]
        else:
            head = part.clone() if part is not None else None
            rest = None
        if head is None or head.ndim < 3 or head.shape[2] != seg_v.shape[2]:
            head = torch.ones((1, 1) + tuple(seg_v.shape[2:]), dtype=torch.float32)
        head[:, :, :held] = 0.0
        if seg_a is None:
            return head
        if not rest:
            rest = [torch.ones((1, 1) + tuple(t.shape[2:]), dtype=torch.float32) for t in seg_a]
        for t in rest:
            if t.ndim > max(audio_dim, -audio_dim - 1) and held_a:
                t.narrow(audio_dim, 0, held_a).zero_()
        return NestedTensor([head] + rest)


NODE_CLASS_MAPPINGS = {
    "MpiWindowedSampler": MpiWindowedSampler,
    "MpiStepWindowedSampler": MpiStepWindowedSampler,
    "MpiChainedWindowSampler": MpiChainedWindowSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MpiWindowedSampler": "Mpi Windowed Sampler",
    "MpiStepWindowedSampler": "Mpi Step Windowed Sampler",
    "MpiChainedWindowSampler": "Mpi Chained Window Sampler",
}


if __name__ == "__main__":
    # Self-check for the audio window. Run it with ComfyUI on sys.path, e.g.
    #   python -c "import sys, runpy; sys.path.insert(0, r'<ComfyUI>'); \
    #              runpy.run_path(r'<this file>', run_name='__main__')"
    # The numbers are H3's real ones, taken from the case that exposed the bug:
    # a 124-frame clip (T=37) planned as [(0, 22), (15, 37)], audio sized by
    # MiniMaxH3AV as round(124 * 5/3) = 207 tokens.
    G, R, TOTAL, REF = 5, 4, 37, 207
    assert latent_to_frames(TOTAL, G, R) == 124, latent_to_frames(TOTAL, G, R)
    assert latent_to_frames(22, G, R) == 73

    full = _audio_span(0, TOTAL, TOTAL, G, R, REF)
    assert full == (0, REF), f"a window covering the clip must take all the audio: {full}"

    spans = [(0, 22), (15, 37)]
    got = [_audio_span(s, e, TOTAL, G, R, REF) for s, e in spans]
    assert got == [(0, 122), (85, 207)], got
    # Equal-length windows must get equal-length audio, or the packed layout
    # describes a different tensor in each pass.
    lengths = {a1 - a0 for a0, a1 in got}
    assert lengths == {122}, lengths
    # The tail window has to reach the end of the track: dropping the last tokens
    # would desync the closing frames, which is where a listener checks first.
    assert got[-1][1] == REF, got[-1]
    # And the offset has to advance with the window, which is the whole bug: the
    # second window previously started at audio 0 like the first.
    assert got[1][0] > got[0][0], got

    # Degenerate inputs stay harmless rather than raising mid-render.
    assert _audio_span(0, 0, 0, G, R, REF) == (0, REF)
    assert _audio_span(0, TOTAL, TOTAL, G, R, 0) == (0, 0)

    a = torch.zeros((1, 32, 2, REF))
    other = torch.zeros((1, 8, 3))          # not time-shaped: must pass through
    sliced = _slice_rest((a, other), 85, 207, REF)
    assert sliced[0].shape[-1] == 122, sliced[0].shape
    assert sliced[1] is other, "a non-matching stream must not be sliced"
    assert _slice_rest(None, 0, 1, REF) is None

    print("sampler self-check OK")

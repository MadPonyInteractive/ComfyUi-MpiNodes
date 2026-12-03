"""Reference token pruning for MiniMax H3 (Cubric Studio MPI-1727).

H3 carries every reference picture and video as rows through every sampling step. Most of those rows are flat
background or content that does not change between frames. Here each reference is scored the way a video codec
would spend bits on it, and the tokens it would spend nothing on are dropped before the transformer runs. The idea
is CodecOPSD's (Wang et al., arXiv 2611.31184, its training-free arm); this is our own implementation in plain
torch, with no codec binary, so it runs wherever ComfyUI runs.

Per 16 x 16 luma block (an H3 token is 32 x 32 px = 2 x 2 blocks):
- a picture, and the first frame of a video: the residual left after the best of four simple intra predictions
  (DC, horizontal, vertical, plane) from the row above and the column left of the block;
- a later video frame: integer motion search against the previous frame and the residual after motion
  compensation, or the intra residual where that is smaller;
- the residual goes through a 4 x 4 DCT and a dead-zone quantizer, so detail a codec would quantize away counts as
  nothing, and a block whose residual quantizes to nothing is "skipped": no motion either.

A token takes the largest motion and the largest residual over its blocks and over the pixel frames of its token
frame (H3: 17n + 5 frames -> 5n + 2 token frames). Pictures keep a token by threshold; videos keep a share, the
highest residual rank x (1 + motion rank) first.

The top half needs only torch (tests load it alone); the ComfyUI node imports comfy lazily.
"""
import math

import torch
import torch.nn.functional as F

TOKEN = 32
BLOCK = 16
H3_GRID = (4, 17)  # pixel frames per token frame after a clip's first frame, frames per VAE clip

PICTURE = {"qp": 35.0, "residual": 1.5, "residual_short_side": 1024}
VIDEO = {"qp": 27.0, "residual": 0.6, "motion_px": 5.0, "search": 16, "drop": 0.7}


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------

def to_luma(frames):
    """IMAGE [T, H, W, 3] or [H, W, 3] (float 0..1 or uint8) -> float32 luma [T, H', W'] on 0..255, H' / W'
    reflect-padded at the bottom / right to multiples of 32."""
    x = frames if frames.ndim == 4 else frames[None]
    x = x.float() if frames.dtype == torch.uint8 else x.float() * 255.0
    y = (x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114).round().clamp(0, 255)
    ph, pw = -y.shape[1] % TOKEN, -y.shape[2] % TOKEN
    if ph or pw:
        y = F.pad(y[:, None], (0, pw, 0, ph), mode="reflect")[:, 0]
    return y


def frame_groups(num_frames, grid=H3_GRID):
    """First pixel frame of each token frame: each VAE clip of `grid[1]` frames is its first frame alone, then
    groups of `grid[0]` frames."""
    step, clip = grid
    starts = []
    for start in range(0, num_frames, clip):
        starts.append(start)
        starts.extend(range(start + 1, min(start + clip, num_frames), step))
    return starts


# ---------------------------------------------------------------------------
# Residual through a 4 x 4 DCT and a dead-zone quantizer
# ---------------------------------------------------------------------------

def _dct4(device):
    k = torch.arange(4, dtype=torch.float32, device=device)
    c = torch.cos(math.pi * (2 * k[None] + 1) * k[:, None] / 8)
    c[0] /= math.sqrt(2)
    return c * math.sqrt(2 / 4)


def qstep(qp):
    """H.264 quantizer step of a QP (doubles every 6)."""
    return 0.625 * 2 ** (qp / 6)


def coded_residual(res, qp, deadzone):
    """Residual [N, H, W] (H, W multiples of 16) -> per 16 x 16 block the sum of the |residual| a codec would keep
    [N, H/16, W/16]: 4 x 4 DCT, levels rounded toward zero with `deadzone` (H.264: 1/3 intra, 1/6 inter), back to
    pixels."""
    n, h, w = res.shape
    c = _dct4(res.device)
    blocks = res.reshape(n, h // 4, 4, w // 4, 4).permute(0, 1, 3, 2, 4)
    coef = c @ blocks @ c.T
    q = qstep(qp)
    level = torch.floor(coef.abs() / q + deadzone)
    rec = c.T @ (torch.sign(coef) * level * q) @ c
    per4 = rec.abs().sum((-1, -2))  # [n, h/4, w/4]
    return per4.reshape(n, h // BLOCK, 4, w // BLOCK, 4).sum((2, 4))


# ---------------------------------------------------------------------------
# Intra prediction
# ---------------------------------------------------------------------------

def intra_residual(y):
    """Luma [N, H, W] -> residual [N, H, W] of each 16 x 16 block against the best (least |error|) of DC,
    vertical, horizontal and plane prediction from the row above and the column left of the block (128 past the
    frame's edge)."""
    n, h, w = y.shape
    bh, bw = h // BLOCK, w // BLOCK
    blocks = y.reshape(n, bh, BLOCK, bw, BLOCK).permute(0, 1, 3, 2, 4)  # [n, bh, bw, 16, 16]
    pad = F.pad(y[:, None], (1, 0, 1, 0), value=128.0)[:, 0]          # [n, h + 1, w + 1]
    top = pad[:, 0:h:BLOCK, 1:].reshape(n, bh, bw, BLOCK)
    left = pad[:, 1:, 0:w:BLOCK].reshape(n, bh, BLOCK, bw).permute(0, 1, 3, 2)
    corner = pad[:, 0:h:BLOCK, 0:w:BLOCK]
    dc = ((top.sum(-1) + left.sum(-1)) / (2 * BLOCK))[..., None, None].expand_as(blocks)
    vert = top[..., None, :].expand_as(blocks)
    horiz = left[..., :, None].expand_as(blocks)
    i = torch.arange(1, 9, dtype=torch.float32, device=y.device)
    before_top = torch.cat([top[..., :7].flip(-1), corner[..., None]], -1)
    before_left = torch.cat([left[..., :7].flip(-1), corner[..., None]], -1)
    hgrad = (i * (top[..., 8:] - before_top)).sum(-1)
    vgrad = (i * (left[..., 8:] - before_left)).sum(-1)
    b, c = (5 * hgrad + 32) / 64, (5 * vgrad + 32) / 64
    a = 16 * (left[..., 15] + top[..., 15])
    j = torch.arange(BLOCK, dtype=torch.float32, device=y.device) - 7
    plane = (a[..., None, None] + b[..., None, None] * j[None, :] + c[..., None, None] * j[:, None] + 16) / 32
    errs = blocks[None] - torch.stack([dc, vert, horiz, plane.clamp(0, 255)])  # [4, n, bh, bw, 16, 16]
    best = errs.abs().sum((-1, -2)).argmin(0)
    res = torch.gather(errs, 0, best[None, ..., None, None].expand(1, *errs.shape[1:]))[0]
    return res.permute(0, 1, 3, 2, 4).reshape(n, h, w)


# ---------------------------------------------------------------------------
# Motion
# ---------------------------------------------------------------------------

def _shift(x, dy, dx):
    """x [N, H, W] -> out[y, x] = x[y + dy, x + dx], edges replicated."""
    if dy == 0 and dx == 0:
        return x
    n, h, w = x.shape
    p = max(abs(dy), abs(dx))
    xp = F.pad(x[:, None], (p, p, p, p), mode="replicate")[:, 0]
    return xp[:, p + dy:p + dy + h, p + dx:p + dx + w]


def _block_sad(cur, ref, size):
    n, h, w = cur.shape
    return (cur - ref).abs().reshape(n, h // size, size, w // size, size).sum((2, 4))


def _full_search(cur, ref, radius, size):
    """Best integer vector per `size` block within +-radius. Ties keep the shortest vector."""
    n, h, w = cur.shape
    best_sad = torch.full((n, h // size, w // size), float("inf"), device=cur.device)
    best = torch.zeros((n, h // size, w // size, 2), dtype=torch.long, device=cur.device)
    offsets = sorted(((dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)),
                     key=lambda o: (abs(o[0]) + abs(o[1]), o))
    for dy, dx in offsets:
        sad = _block_sad(cur, _shift(ref, dy, dx), size)
        better = sad < best_sad
        best_sad = torch.where(better, sad, best_sad)
        best[better] = torch.tensor([dy, dx], device=cur.device)
    return best


def _per_block(field, size):
    """[N, bh, bw, ...] -> per pixel [N, bh * size, bw * size, ...]."""
    return field.repeat_interleave(size, 1).repeat_interleave(size, 2)


class _Mover:
    """Block-wise motion compensation of ref [N, H, W]: `take(vec, d)` = each `size` block of ref moved by its
    vector vec [N, bh, bw, 2] plus the shared offset d, edges replicated. The flat index of vec is built once, so
    trying a 3 x 3 neighbourhood costs nine index adds and nine gathers."""

    def __init__(self, ref, vec, size, margin):
        n, h, w = ref.shape
        m = int(vec.abs().max().item()) + margin
        self.pad = F.pad(ref[:, None], (m, m, m, m), mode="replicate")[:, 0].reshape(-1)
        self.wp = w + 2 * m
        hp_ = h + 2 * m
        ys = torch.arange(h, device=ref.device)[None, :, None] + m + _per_block(vec[..., 0], size)
        xs = torch.arange(w, device=ref.device)[None, None, :] + m + _per_block(vec[..., 1], size)
        frame = torch.arange(n, device=ref.device)[:, None, None] * (hp_ * self.wp)
        self.base = frame + ys * self.wp + xs

    def take(self, dy=0, dx=0):
        return self.pad.take(self.base + (dy * self.wp + dx))


def _compensate(ref, vec, size):
    """Prediction of each `size` block from `ref` moved by its vector vec [N, bh, bw, 2]."""
    return _Mover(ref, vec, size, 0).take()


def _refine(cur, ref, centre, size):
    """Best of the zero vector and the 3 x 3 neighbourhood of each block's `centre` vector [N, bh, bw, 2]
    (blocks of `size` px). The zero vector is tried first, so a tie keeps it."""
    best_sad = _block_sad(cur, ref, size)
    best = torch.zeros_like(centre)
    mover = _Mover(ref, centre, size, 1)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sad = _block_sad(cur, mover.take(dy, dx), size)
            better = sad < best_sad
            best_sad = torch.where(better, sad, best_sad)
            best = torch.where(better[..., None], centre + torch.tensor([dy, dx], device=cur.device), best)
    return best


def motion_search(cur, ref, radius):
    """Integer motion per 16 x 16 block of cur [N, H, W] against ref, coarse to fine: a full search on 4x smaller
    frames, then a 3 x 3 refine on 2x smaller frames and again at full size.
    Returns (vectors [N, bh, bw, 2] in px, compensated prediction [N, H, W])."""
    half_c, half_r = F.avg_pool2d(cur[:, None], 2)[:, 0], F.avg_pool2d(ref[:, None], 2)[:, 0]
    small_c, small_r = F.avg_pool2d(half_c[:, None], 2)[:, 0], F.avg_pool2d(half_r[:, None], 2)[:, 0]
    vec = _full_search(small_c, small_r, max(1, radius // 4), BLOCK // 4)
    vec = _refine(half_c, half_r, vec * 2, BLOCK // 2)
    vec = _refine(cur, ref, vec * 2, BLOCK)
    return vec, _compensate(ref, vec, BLOCK)


# ---------------------------------------------------------------------------
# Signals and masks
# ---------------------------------------------------------------------------

def _to_tokens(blocks, reduce):
    """[N, H/16, W/16] -> [N, H/32, W/32], max or sum over each 2 x 2 blocks."""
    n, bh, bw = blocks.shape
    x = blocks.reshape(n, bh // 2, 2, bw // 2, 2)
    return x.amax((2, 4)) if reduce == "max" else x.sum((2, 4))


def picture_signals(y, qp=PICTURE["qp"]):
    """Luma [N, H, W] -> per token mean |coded intra residual| [N, H/32, W/32]."""
    res = coded_residual(intra_residual(y), qp, 1 / 3)
    return _to_tokens(res, "sum") / (TOKEN * TOKEN)


def video_signals(y, grid=H3_GRID, qp=VIDEO["qp"], search=VIDEO["search"], chunk=8):
    """Luma [T, H, W] -> (motion px, mean |coded residual|), each [T', H/32, W/32] on the token frames of `grid`.
    Frame 0 is intra; each later frame is predicted from the frame before it, or intra where that is cheaper."""
    t = y.shape[0]
    shape = (t, y.shape[1] // BLOCK, y.shape[2] // BLOCK)
    motion = torch.zeros(shape, device=y.device)
    resid = torch.zeros(shape, device=y.device)
    resid[0] = coded_residual(intra_residual(y[:1]), qp, 1 / 3)[0]
    for s in range(1, t, chunk):
        cur, ref = y[s:s + chunk], y[s - 1:s - 1 + chunk][: y[s:s + chunk].shape[0]]
        vec, pred = motion_search(cur, ref, search)
        inter = coded_residual(cur - pred, qp, 1 / 6)
        intra = coded_residual(intra_residual(cur), qp, 1 / 3)
        use_inter = inter <= intra
        r = torch.where(use_inter, inter, intra)
        mv = torch.where(use_inter, vec.float().norm(dim=-1), torch.zeros_like(r))
        motion[s:s + chunk] = mv * (r > 0)  # skipped: nothing coded, no motion either
        resid[s:s + chunk] = r
    bounds = frame_groups(t, grid) + [t]
    spans = list(zip(bounds, bounds[1:]))
    mt = torch.stack([_to_tokens(motion[a:b], "max").amax(0) for a, b in spans])
    rt = torch.stack([_to_tokens(resid[a:b], "sum").amax(0) for a, b in spans]) / (TOKEN * TOKEN)
    return mt, rt


def _rank(x):
    """Percentile rank in [0, 1] of every entry, ties at their mean rank; all zeros when x does not vary."""
    flat = x.reshape(-1).float()
    if flat.numel() <= 1 or bool(flat.max() == flat.min()):
        return torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    vals, order = torch.sort(flat)
    _, counts = torch.unique_consecutive(vals, return_counts=True)
    start = torch.cumsum(counts, 0) - counts
    mean = torch.repeat_interleave(start + (counts - 1) / 2.0, counts)
    out = torch.empty_like(mean)
    out[order] = mean
    return (out / (flat.numel() - 1)).reshape(x.shape)


def picture_keep(image, settings=PICTURE):
    """IMAGE [H, W, 3] or [1, H, W, 3] -> bool keep mask [1, ceil(H/32), ceil(W/32)] (CPU); at least one kept."""
    y = to_luma(image)[:1]
    res = picture_signals(y, settings["qp"])
    thr = settings["residual"]
    s0 = settings.get("residual_short_side")
    if s0:
        thr *= math.sqrt(s0 / max(s0, min(y.shape[1], y.shape[2])))
    keep = res > thr
    if not keep.any():
        keep.view(-1)[0] = True
    return keep.cpu()


def video_keep(frames, grid=H3_GRID, settings=VIDEO, drop=None):
    """IMAGE frames [T, H, W, 3] -> bool keep mask [T', ceil(H/32), ceil(W/32)] (CPU) on H3's token frames.
    Drops `drop` of the tokens (default the settings' 0.7), lowest residual rank x (1 + motion rank) first, unless
    the threshold decision alone already drops more. At least one token kept."""
    drop = settings["drop"] if drop is None else drop
    y = to_luma(frames)
    motion, res = video_signals(y, grid, settings["qp"], settings["search"])
    h, w = y.shape[1], y.shape[2]
    keep = (motion >= settings["motion_px"] * math.sqrt(h * w / (480 * 640))) | (res > settings["residual"])
    if drop and 1.0 - float(keep.float().mean()) < drop:
        score = _rank(res) * (1.0 + _rank(motion))
        k = max(1, round((1.0 - drop) * score.numel()))
        keep = torch.zeros(score.numel(), dtype=torch.bool, device=score.device)
        keep[torch.argsort(score.reshape(-1), descending=True, stable=True)[:k]] = True
        keep = keep.reshape(score.shape)
    if not keep.any():
        keep.view(-1)[0] = True
    return keep.cpu()

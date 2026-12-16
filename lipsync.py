"""Lipsync nodes (Cubric Studio MPI-538): a square crop that follows a tracked face, with a lower-face mask, and
the paste of a re-rendered crop back into the full frames, colour-matched. Only the lower face is re-made; the
rest of the shot stays the source's. torch + numpy only, no ComfyUI import, so tests/test_lipsync.py loads this
file as it is."""
import numpy as np  # type: ignore
import torch  # type: ignore
import torch.nn.functional as F  # type: ignore

FACE_CROP = "MPI_FACE_CROP"
_MIN_PX = 20  # a mask with fewer pixels than this on a frame is "no face on this frame"
_GRADE_FRAMES = 3
_LIPS_FREE_GROW = 40  # px at a 512 crop: the bench's lips-free guide mask (MPI-538 fix A4)
_LIPS_MIN_SHARE = 0.1  # a mouth-mask blob under this share of the biggest is a speck, not lip (an open mouth's two lips stay)
_LIPS_MAX_SHARE = 0.15  # a mouth-track object bigger than this share of the face box is a face/beard/jaw, not lips (lips 0.01-0.06)
_EAR_MAX_SHARE = 0.25  # an ear-track object bigger than this share of the face box is a head or hair, not an ear


def _box(m):
    """(x0, y0, x1, y1) of a (H, W) bool mask, or None when it is (near) empty."""
    if int(m.sum()) < _MIN_PX:
        return None
    ys = torch.nonzero(m.any(1)).flatten()
    xs = torch.nonzero(m.any(0)).flatten()
    return int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])


def _blobs(m, min_share=None):
    """m with only its largest blob (min_share None), or every blob at least min_share of the largest one's size.
    Labelled only around the mask, on the frame's own 4 px grid, so the blobs are the ones a whole-frame pass finds:
    the whole 2432x1408 frame, three times a frame, took ~45 s of a 192-frame Video Detailer crop (MPI-557)."""
    if not bool(m.any()):
        return m
    h, w = m.shape
    ys, xs = torch.nonzero(m.any(1)).flatten(), torch.nonzero(m.any(0)).flatten()
    y0, x0 = max(0, (int(ys[0]) // 4 - 2) * 4), max(0, (int(xs[0]) // 4 - 2) * 4)
    y1, x1 = min(h, (int(ys[-1]) // 4 + 3) * 4), min(w, (int(xs[-1]) // 4 + 3) * 4)
    out = torch.zeros_like(m)
    out[y0:y1, x0:x1] = _blobs_in(m[y0:y1, x0:x1], min_share)
    return out


def _blobs_in(m, min_share):
    """_blobs on the whole of m. Blobs are found at a quarter of the size, grown by one cell, so pieces a few px
    apart stay one blob."""
    h, w = m.shape
    low = F.max_pool2d(m[None, None].float(), 4, 4, ceil_mode=True)
    low = _max_square(low)[0, 0]
    lab = torch.arange(1, low.numel() + 1, dtype=torch.float32).reshape(low.shape) * low
    while True:  # every cell takes its blob's highest id
        nxt = _max_square(lab) * low
        if torch.equal(nxt, lab):
            break
        lab = nxt
    lab = lab.repeat_interleave(4, 0).repeat_interleave(4, 1)[:h, :w]
    ids, counts = torch.unique(lab[m], return_counts=True)  # each blob's size in real mask pixels
    keep_ids = ids[counts.argmax()][None] if min_share is None else ids[counts >= min_share * counts.max()]
    return m & torch.isin(lab, keep_ids)


def _face_box(m):
    """_box of the face's largest blob only. A stray mask pixel far from the face (SAM3 left one on i2v_006's last
    frame, 440 px away) stretched the box across the frame, and the smoothing spread that over the last 4 frames:
    the zoom crop leapt out, the face shrank in it and the re-made jaw fell apart (MPI-538, LipSync 15)."""
    if int(m.sum()) < _MIN_PX:
        return None
    return _box(_blobs(m))


def _smooth(a):
    """Mean over 7 frames, edges held: (n, k) -> (n, k)."""
    pad = np.pad(a, ((3, 3), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, c], np.ones(7) / 7, mode="valid") for c in range(a.shape[1])], 1)


def _masks(mask, n, h, w):
    m = (mask if mask.dim() == 3 else mask.unsqueeze(0)).float().cpu()
    if m.shape[1:] != (h, w):
        m = F.interpolate(m[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0]
    if m.shape[0] == 1 and n > 1:
        m = m.expand(n, h, w)
    if m.shape[0] != n:
        raise ValueError(f"MpiFaceTrackCrop: mask has {m.shape[0]} frames, the video {n}")
    return m > 0.5


def _max_cross(x):
    """Each pixel takes the max of itself and its 4 neighbours (outside the image ignored), on the last two dims.
    F.max_pool2d's 3x3 gives the same values, but on the CPU over one channel it is ~100x slower than these shifted
    maxima (a 1290x1290 mask: 63-92 ms a pass against well under 1 ms), and the mask growth runs it hundreds of times a
    frame: 12 of a 2912x1680 Lip Sync run's 20 minutes (MPI-538, 2026-12-11)."""
    y = x.clone()
    y[..., 1:, :] = torch.maximum(y[..., 1:, :], x[..., :-1, :])
    y[..., :-1, :] = torch.maximum(y[..., :-1, :], x[..., 1:, :])
    y[..., :, 1:] = torch.maximum(y[..., :, 1:], x[..., :, :-1])
    y[..., :, :-1] = torch.maximum(y[..., :, :-1], x[..., :, 1:])
    return y


def _max_square(x):
    """_max_cross over the full 3x3 square: rows, then columns of that."""
    y = x.clone()
    y[..., 1:, :] = torch.maximum(y[..., 1:, :], x[..., :-1, :])
    y[..., :-1, :] = torch.maximum(y[..., :-1, :], x[..., 1:, :])
    z = y.clone()
    z[..., :, 1:] = torch.maximum(z[..., :, 1:], y[..., :, :-1])
    z[..., :, :-1] = torch.maximum(z[..., :, :-1], y[..., :, 1:])
    return z


def _dilate(m, r):
    """Grow a (H, W) or (N, H, W) 0/1 float mask by r px: square and cross 3x3 passes in turn make an octagon,
    close to the ellipse kernel the bench used at a fraction of a big kernel's cost."""
    x = m
    for k in range(int(r)):
        x = _max_square(x) if k % 2 == 0 else _max_cross(x)
    return x


def _lips_of_objects(objs, box):
    """The lips among one frame's mouth-track objects (k, H, W): every object no bigger than _LIPS_MAX_SHARE of the
    face box whose centre sits across the face and from 0.4 of its height down to 0.6 of a face below it. 'mouth,
    lips and jaw' also tracks the whole face (a moustache face, c06: 116/124 frames) and a beard (c11, mostly BELOW the
    face box, which SAM3 'face' stops above the beard; the lips sit under that box too), and both used to count as lips
    (MPI-538). Each object is judged by its own lip blobs (_blobs, _LIPS_MIN_SHARE): a 1-2 px speck ~250 px away in
    H1's lips object put its box's centre off the face on frame 113, and the lips were thrown out (MPI-538)."""
    x0, y0, x1, y1 = box
    fw, fh = x1 - x0 + 1, y1 - y0 + 1
    out = torch.zeros(objs.shape[1:], dtype=torch.bool)
    for o in objs:
        o = _blobs(o, _LIPS_MIN_SHARE)
        px = int(o.sum())
        if px < _MIN_PX or px > _LIPS_MAX_SHARE * fw * fh:
            continue
        bx0, by0, bx1, by1 = _box(o)
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        if x0 <= cx <= x1 and y0 + 0.4 * fh <= cy <= y1 + 0.6 * fh:
            out |= o
    return out


def _ears_of_objects(objs, box, lips):
    """The ears among one frame's 'ear' track objects (k, H, W): every object no bigger than _EAR_MAX_SHARE of the
    face box, centred no further than half a face beside it and between its top and just below its bottom, and not
    touching the lips (a jaw or mouth taken for an ear would put the mouth back to the source). An ear sits on
    SAM3 'face''s outline at the height of the nose and lips, so on a near profile the lower-face mask (the face from
    the cut down, grown) took it in and the ear was re-made on every frame (MPI-1975, ACP tests flowLipSync_002)."""
    x0, y0, x1, y1 = box
    fw, fh = x1 - x0 + 1, y1 - y0 + 1
    out = torch.zeros(objs.shape[1:], dtype=torch.bool)
    for o in objs:
        px = int(o.sum())
        if px < _MIN_PX or px > _EAR_MAX_SHARE * fw * fh or bool((o & lips).any()):
            continue
        bx0, by0, bx1, by1 = _box(o)
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        if x0 - 0.5 * fw <= cx <= x1 + 0.5 * fw and y0 <= cy <= y1 + 0.2 * fh:
            out |= o
    return out


def _cut_ears(m, ears, lips, grow):
    """m (a grown lower-face mask, 0/1 float) with the ears grown by `grow` px taken out, the lips never: the paste
    feathers the mask's edge, so an ear cut to its own outline would still be half blended."""
    if not bool(ears.any()):
        return m
    out = _dilate(ears.float(), grow) > 0
    if bool(lips.any()):
        out &= ~(_dilate(lips.float(), grow) > 0)
    return m.masked_fill(out, 0.0)


def _follow_face(objects, n, h, w, held=None):
    """One face per frame from the 'face' track's objects (a (n, k, H, W) tensor or a callable frame -> (k, H, W)):
    the first face found, then the same object for as long as SAM3 holds it. SAM3 never hands an id back, so a face
    it lost and found again is a NEW object: when the followed one is gone, the face is the new object nearest where
    it was, or one it followed before, back under its own id. Any other object seen before the loss is someone else
    and is never taken. H1 (MPI-538, 2026-12-11): object 0 on frames 0-62, the same face as objects 1, 2, 3 after
    that (3 gone on 104-105, back on 106-108); the Flow kept object 0 only, so frames 63-121 had no mask and the
    source mouth stayed.
    held(i, box) -> True when frame i's lips sit where a face in `box` has them (_lips_of_objects): while the lost
    face's lips are still there, the face is too and SAM3 only missed it, so a new object is taken only if those lips
    are its own. H1 again (2026-12-11, the engine's own tracks): SAM3 lost her face in a broad grin on f108-110 and
    found a 'face' printed on the book she holds up on f111, ~270 px away; the follow took it, the crop slid onto the
    book and her last second kept the source mouth, while the mouth track held her lips in place throughout. After a
    cut the lips leave with the face, and the nearest new face is taken as before."""
    out = torch.zeros(n, h, w, dtype=torch.bool)
    cur, last, seen, mine = None, None, set(), set()
    for i in range(n):
        objs = objects(i) if callable(objects) else objects[i]
        k = int(objs.shape[0])
        m = _masks(objs, k, h, w) if k else None
        here = {j: b for j in range(k) if (b := _face_box(m[j])) is not None}
        if cur not in here:
            new = [j for j in here if j in mine or j not in seen] if last is not None else list(here)
            if new and last is not None and held is not None and held(i, last):
                new = [j for j in new if held(i, here[j])]
            cur = None
            if new and last is None:
                cur = min(new)
            elif new:
                cx, cy = (last[0] + last[2]) / 2, (last[1] + last[3]) / 2
                cur = min(new, key=lambda j: ((here[j][0] + here[j][2]) / 2 - cx) ** 2 + ((here[j][1] + here[j][3]) / 2 - cy) ** 2)
        if cur is not None:
            out[i] = m[cur]
            last = here[cur]
            mine.add(cur)
        seen |= set(here)
    return out


def _shifted(m, dx, dy):
    """A (H, W) mask moved by (dx, dy) px; what moves off the frame is dropped."""
    h, w = m.shape
    out = torch.zeros_like(m)
    if abs(dx) < w and abs(dy) < h:
        out[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = m[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return out


def _resample(m, x0, y0, sw, sh, size):
    """The (sw x sh) box at (x0, y0) of a 2-D float mask, in its pixels (fractions allowed), as size x size, bilinear."""
    j = (torch.arange(size, dtype=torch.float32) + 0.5) / size
    gx = 2 * (x0 + j * sw) / m.shape[1] - 1
    gy = 2 * (y0 + j * sh) / m.shape[0] - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], -1)[None]
    return F.grid_sample(m[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]


def _small_square_masks(face, lips, has_face, cut, x0, y0, sw, sh, grow, hard_cut, lips_grow, size, ears=None):
    """track_crop's mask and lips mask for one frame when the masks are a smaller copy of the clip: the square
    (x0, y0, sw, sh) is in the masks' pixels and may fall between them, so it is resampled, not sliced. Grown only
    around the square, as the full-size path grows only inside it."""
    if not has_face:
        return torch.zeros(size, size), torch.zeros(size, size)
    h, w = face.shape
    pad = max(grow, lips_grow) + 2
    rx0, ry0 = max(0, int(np.floor(x0)) - pad), max(0, int(np.floor(y0)) - pad)
    rx1, ry1 = min(w, int(np.ceil(x0 + sw)) + pad), min(h, int(np.ceil(y0 + sh)) + pad)
    fm = face.clone()
    fm[:int(cut)] = False
    if _box(lips):
        fm |= lips
    m = _dilate(fm[ry0:ry1, rx0:rx1].float(), grow)
    if hard_cut:
        m[:max(0, int(round(cut - ry0 - grow / 2)))] = 0
    if ears is not None:
        m = _cut_ears(m, ears[ry0:ry1, rx0:rx1], lips[ry0:ry1, rx0:rx1], max(1, grow // 2))
    lc = lips[ry0:ry1, rx0:rx1].float()
    if bool(lc.any()):
        lc = _dilate(lc, lips_grow)
    m = _resample(m, x0 - rx0, y0 - ry0, sw, sh, size)
    lc = _resample(lc, x0 - rx0, y0 - ry0, sw, sh, size)
    return (m > 0.5).float(), (lc > 0.5).float()


def track_crop(images, face_mask, mouth_mask=None, size=512, zoom=True, scale=1.9, top_cut=0.35, hard_cut=False,
               mouth_objects=None, frames=None, src_size=None, face_objects=None, ear_objects=None):
    """Per frame: a square around the face (box smoothed over 7 frames so the crop does not shake), scaled to
    size x size, and the lower-face mask in the same space.

    zoom: the square's side follows the face per frame, so a subject walking at the camera stays the same size in
    the crop; off = one side for the whole clip (the largest face x scale).
    The mask is the face from a cut line down, plus the lips, grown by 12% of the face. The cut sits top_cut of
    the way from the lips' top up to the face's top (0.35 reaches the nose; ~0.1 is just above the lips, for
    cartoon faces whose big eyes sit low). hard_cut re-cuts after the grow, which pushes the edge back up.
    The mouth mask may hold every tracked object: only its pixels inside the face's box count, and of those only
    the lips' own blobs (any blob under _LIPS_MIN_SHARE of the biggest is dropped): SAM3 leaves 1-2 px specks
    50-110 px above the lips on some frames, and the lips' top jumped up to them, putting the cut on the eyes on
    half of a streamer's frames (MPI-538, STR1). The cut is smoothed over 7 frames like the box, so it no longer
    jumps between frames.
    mouth_objects (instead of mouth_mask): the mouth track's objects one by one, a (n, k, H, W) tensor or a callable
    frame -> (k, H, W) bool; the lips are picked per frame by _lips_of_objects, so they may lie below the face box.
    A frame with a face but no lips takes the cut and a lips box (as a filled rectangle) interpolated, in face-box
    terms, from the frames that have lips; with no lips anywhere the cut sits half way down the face.
    face_objects (instead of face_mask's pixels): the face track's objects, like mouth_objects; the face is followed
    across SAM3's id changes (_follow_face).
    ear_objects (like mouth_objects): SAM3 'ear' objects; the ears beside this face (_ears_of_objects), grown by half
    the mask's grow, are taken out of the mask after it is grown, so a near profile's ear stays the source's.
    A frame with no face but with lips where the nearest face's lips were (within half a face) takes that face moved
    with the lips: SAM3 'face' found no face on H1's smiling profile, frames 109-121, while the mouth track still had
    her lips (MPI-538). Frames with no face and no such lips get an empty mask and an interpolated crop.
    Also returned: the lips-free mask, 1 everywhere but 0 over the lips grown by 40 px at 512 (scaled with size),
    for source frames used as LTXVAddGuide keyframes: they hold the head and jaw, the lips stay free.
    frames (with src_size = (W, H)): the full-size frames come from here, an iterable of [k, H, W, 3] float chunks in
    order (a decoder reading the file a few frames at a time), and images/masks may be a SMALLER copy of the clip: the
    face is found on the masks at their own size, the squares are placed in the full frame's pixels, and only each
    square is cut from the full-size frames. A 4K clip held whole was 12.4 GB and ran a Pod out of RAM (MPI-1829)."""
    if frames is None:
        img = images[..., :3].float().cpu()
        n, h, w, _ = img.shape
        W, H = w, h
        frames = (img[i:i + 8] for i in range(0, n, 8))
    else:
        fm0 = face_mask if face_mask.dim() == 3 else face_mask.unsqueeze(0)
        n, h, w = int(fm0.shape[0]), int(fm0.shape[1]), int(fm0.shape[2])
        W, H = int(src_size[0]), int(src_size[1])
    kx, ky = W / w, H / h
    same = W == w and H == h
    def held(i, box):  # frame i's lips sit where a face in box has them (_follow_face)
        objs = mouth_objects(i) if callable(mouth_objects) else mouth_objects[i]
        return bool(objs.shape[0]) and int(_lips_of_objects(_masks(objs, objs.shape[0], h, w), box).sum()) >= _MIN_PX

    face = (_masks(face_mask, n, h, w) if face_objects is None
            else _follow_face(face_objects, n, h, w, held if mouth_objects is not None else None))
    mouth = _masks(mouth_mask, n, h, w) if mouth_mask is not None else torch.zeros_like(face)

    fb = [_face_box(face[i]) for i in range(n)]

    def lips_at(i, box=None):
        box = box or fb[i]
        x0, y0, x1, y1 = box
        if mouth_objects is not None:
            objs = mouth_objects(i) if callable(mouth_objects) else mouth_objects[i]
            lips = (_lips_of_objects(_masks(objs, objs.shape[0], h, w), box) if objs.shape[0]
                    else torch.zeros(h, w, dtype=torch.bool))
        else:
            inbox = torch.zeros(h, w, dtype=torch.bool)
            inbox[y0:y1 + 1, x0:x1 + 1] = True
            lips = mouth[i] & inbox
        return _blobs(lips, _LIPS_MIN_SHARE) if int(lips.sum()) >= _MIN_PX else lips

    known = [i for i, b in enumerate(fb) if b is not None]
    if known and (mouth_mask is not None or mouth_objects is not None):
        for i in range(n):
            if fb[i] is not None:
                continue
            j = min(known, key=lambda t: abs(t - i))
            li, lj = _box(lips_at(i, fb[j])), _box(lips_at(j))
            if li is None or lj is None:
                continue
            dx, dy = round((li[0] + li[2] - lj[0] - lj[2]) / 2), round((li[1] + li[3] - lj[1] - lj[3]) / 2)
            if abs(dx) <= (fb[j][2] - fb[j][0]) / 2 and abs(dy) <= (fb[j][3] - fb[j][1]) / 2:
                face[i] = _shifted(face[j], dx, dy)
                fb[i] = _face_box(face[i])

    idx = [i for i, b in enumerate(fb) if b is not None]
    if not idx:
        raise ValueError("MpiFaceTrackCrop: no face found in any frame. The face must be visible and facing the camera.")
    arr = np.array([fb[i] for i in idx], float)
    sm = _smooth(np.stack([np.interp(range(n), idx, arr[:, k]) for k in range(4)], 1))

    lips_of = {i: lips_at(i) for i in idx}  # once a frame: the cut and the crop both need it
    # The lips box in face-box terms (0 = the box's left/top, 1 = its right/bottom), for frames that have lips
    rel = {}
    for i in idx:
        lb = _box(lips_of[i])
        if lb:
            x0, y0, x1, y1 = fb[i]
            fw_i, fh_i = x1 - x0 + 1, y1 - y0 + 1
            rel[i] = ((lb[0] - x0) / fw_i, (lb[1] - y0) / fh_i, (lb[2] - x0) / fw_i, (lb[3] - y0) / fh_i)
    have = sorted(rel)
    cuts = []
    for i in idx:
        x0, y0, x1, y1 = fb[i]
        if not have:
            cuts.append((y0 + y1) / 2)
            continue
        if i not in rel:  # no lips on this frame: the neighbours' lips box, as a filled rectangle
            r = [float(np.interp(i, have, [rel[j][k] for j in have])) for k in range(4)]
            fw_i, fh_i = x1 - x0 + 1, y1 - y0 + 1
            lx0, ly0 = int(round(x0 + r[0] * fw_i)), int(round(y0 + r[1] * fh_i))
            lx1, ly1 = int(round(x0 + r[2] * fw_i)), int(round(y0 + r[3] * fh_i))
            box = torch.zeros(h, w, dtype=torch.bool)
            box[max(0, ly0):max(0, ly1 + 1), max(0, lx0):max(0, lx1 + 1)] = True
            lips_of[i] = box
        lt = _box(lips_of[i])[1] if _box(lips_of[i]) else (y0 + y1) / 2
        cuts.append(lt - top_cut * (lt - y0))
    cut_sm = _smooth(np.interp(range(n), idx, cuts)[:, None])[:, 0]
    if not same:  # the squares are placed in the full frame's pixels; the masks stay at their own size
        sm = sm * np.array([kx, ky, kx, ky])
    fw, fh = sm[:, 2] - sm[:, 0], sm[:, 3] - sm[:, 1]
    fs = np.maximum(fw, fh)
    if zoom:
        sides = np.clip(np.round(fs * scale), 96, min(W, H)).astype(int)
        growf = np.maximum(6, 0.12 * fs).astype(int)
    else:
        sides = np.full(n, int(min(fs.max() * scale, W, H)))
        growf = np.full(n, max(6, int(0.12 * np.median(fs))))
    cx, cy = (sm[:, 0] + sm[:, 2]) / 2, (sm[:, 1] + sm[:, 3]) / 2 + 0.08 * fh
    ox = np.clip(np.round(cx - sides / 2), 0, W - sides).astype(int)
    oy = np.clip(np.round(cy - sides / 2), 0, H - sides).astype(int)

    def ears_at(i):  # this frame's ears beside its face (mask pixels), or None: no ear track, or no face here
        if ear_objects is None or fb[i] is None:
            return None
        objs = ear_objects(i) if callable(ear_objects) else ear_objects[i]
        if not objs.shape[0]:
            return None
        lips = lips_of.get(i)
        return _ears_of_objects(_masks(objs, objs.shape[0], h, w), fb[i],
                                lips if lips is not None else torch.zeros(h, w, dtype=torch.bool))

    crops, masks, lipc = [], [], []
    for chunk in frames:
        for f in chunk[..., :3].float().cpu():
            i = len(crops)
            if i >= n:
                break
            s, x, y = int(sides[i]), int(ox[i]), int(oy[i])
            c = f[y:y + s, x:x + s].movedim(-1, 0)[None]
            crops.append(F.interpolate(c, size=(size, size), mode="bicubic", align_corners=False,
                                       antialias=True)[0].movedim(0, -1))
        if len(crops) >= n:
            break
    if len(crops) < n:
        raise ValueError(f"MpiFaceTrackCrop: the video has {len(crops)} frames, the masks {n}")
    for i in range(n):
        s, x, y = int(sides[i]), int(ox[i]), int(oy[i])
        if not same:
            m, lc = _small_square_masks(face[i], lips_of.get(i), fb[i] is not None, cut_sm[i], x / kx, y / ky,
                                        s / kx, s / ky, max(1, round(growf[i] / kx)), hard_cut,
                                        max(1, round(_LIPS_FREE_GROW * s / 512 / kx)), size, ears_at(i))
            lipc.append(lc)
            masks.append(m)
            continue
        m = torch.zeros(s, s)
        lc = torch.zeros(s, s)
        if fb[i] is not None:
            lips = lips_of[i]
            cut = int(cut_sm[i])
            fm = face[i].clone()
            fm[:cut] = False
            if _box(lips):
                fm |= lips
            # Grown at the square's own side s, then scaled: the paste scales the mask back to s anyway, and growing
            # it at `size` (g passes over 768x768) was 1.4 s a frame, ~4 of a 192-frame run's 5 minutes (MPI-557).
            m = _dilate(fm[y:y + s, x:x + s].float(), growf[i])
            if hard_cut:
                m[:max(0, int(round(cut - y - growf[i] / 2)))] = 0
            ears = ears_at(i)
            if ears is not None:
                m = _cut_ears(m, ears[y:y + s, x:x + s], lips[y:y + s, x:x + s], max(1, int(growf[i]) // 2))
            lc = lips[y:y + s, x:x + s].float()
            if bool(lc.any()):
                lc = _dilate(lc, max(1, round(_LIPS_FREE_GROW * s / 512)))
        m = F.interpolate(m[None, None], size=(size, size), mode="nearest")[0, 0]
        lipc.append(F.interpolate(lc[None, None], size=(size, size), mode="nearest")[0, 0])
        masks.append((m > 0.5).float())
    info = {"src_w": W, "src_h": H, "size": size, "frames": n,
            "origins": np.stack([ox, oy], 1).tolist(), "sides": sides.tolist()}
    lips_free = 1.0 - (torch.stack(lipc) > 0.5).float()
    return torch.stack(crops).clamp_(0.0, 1.0), torch.stack(masks), info, lips_free


# sRGB D65 <-> CIE LAB, the colour space the bench's grade was measured in.
_M = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]])
_WHITE = torch.tensor([0.950456, 1.0, 1.088754])


def rgb_to_lab(rgb):
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb.clamp_min(0) + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M.T / _WHITE
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    f = torch.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    xyz = torch.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    lin = (xyz @ torch.linalg.inv(_M).T).clamp(0, 1)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055).clamp(0, 1)


def _blur(m, sigma):
    r = int(np.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(m[None, None], (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    return F.conv2d(x, k.view(1, 1, -1, 1))[0, 0]


def _blur_rgb(img, sigma):
    return torch.stack([_blur(img[..., c], sigma) for c in range(img.shape[-1])], -1)


_LUMA = torch.tensor([0.299, 0.587, 0.114])
_LOCK_SCALES = torch.linspace(0.95, 1.05, 11).tolist()
_LOCK_MAX_SHIFT = 3.0  # px; a render further off than this is not the same face drifting, leave it
_LOCK_MIN_CC = 0.6  # the rain clip's frames all matched at 0.88-0.98


def _warp(img, scale, shift, centre):
    """(s, s[, C]) zoomed by `scale` about `centre`, then moved by `shift` (dy, dx): out(p) = img((p - shift - c) / scale + c)."""
    s = img.shape[0]
    t = torch.arange(s, dtype=torch.float32)
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    sy = (yy - shift[0] - centre[0]) / scale + centre[0]
    sx = (xx - shift[1] - centre[1]) / scale + centre[1]
    grid = torch.stack([(2 * sx + 1) / s - 1, (2 * sy + 1) / s - 1], -1)[None]
    x = img.movedim(-1, 0)[None] if img.dim() == 3 else img[None, None]
    y = F.grid_sample(x, grid, mode="bicubic", padding_mode="border", align_corners=False)
    return y[0].movedim(0, -1) if img.dim() == 3 else y[0, 0]


def _shift_of(a, b):
    """(dy, dx) that moves b onto a (a(p) ~ b(p - d)): the cross-correlation peak, sub-pixel by a parabola."""
    r = torch.fft.irfft2(torch.fft.rfft2(a) * torch.conj(torch.fft.rfft2(b)), s=a.shape)
    h, w = r.shape
    py, px = divmod(int(r.argmax()), w)

    def sub(lo, mid, hi):
        den = float(lo - 2 * mid + hi)
        return 0.0 if abs(den) < 1e-12 else 0.5 * float(lo - hi) / den

    dy = py + sub(r[(py - 1) % h, px], r[py, px], r[(py + 1) % h, px])
    dx = px + sub(r[py, (px - 1) % w], r[py, px], r[py, (px + 1) % w])
    return (dy - h if dy > h / 2 else dy), (dx - w if dx > w / 2 else dx)


def _lock(source, render, mask):
    """The zoom + shift that puts the render's face back on the source's, inside the mask, or None when unsure.
    Restore redraws the face ~1 crop px off, in a fresh direction every frame: the pasted head shook at 1.9x the
    source's own jerk (Video Detailer, MPI-557 rain clip). Band-passed luma (detail, not light), windowed by the
    mask's core, cross-correlated over a 0.95-1.05 zoom search."""
    core = 1.0 - _dilate(1.0 - mask.float(), 6)
    if float(core.sum()) < 400:
        return None
    win = _blur(core, 3.0)
    band = lambda img: _blur(img @ _LUMA, 1.0) - _blur(img @ _LUMA, 6.0)
    a, b = band(source) * win, band(render)
    ys, xs = torch.nonzero(core.any(1)).flatten(), torch.nonzero(core.any(0)).flatten()
    c = ((float(ys[0]) + float(ys[-1])) / 2, (float(xs[0]) + float(xs[-1])) / 2)
    best = None
    for sc in _LOCK_SCALES:
        bz = _warp(b, sc, (0.0, 0.0), c)
        d = _shift_of(a, bz * win)
        moved = _warp(bz, 1.0, d, c) * win
        cc = float(torch.corrcoef(torch.stack([a.flatten(), moved.flatten()]))[0, 1])
        if best is None or cc > best[0]:
            best = (cc, sc, d)
    cc, sc, d = best
    if cc < _LOCK_MIN_CC or (d[0] ** 2 + d[1] ** 2) ** 0.5 > _LOCK_MAX_SHIFT:
        return None
    return sc, d, c


def track_paste(images, generated, mask, info, color_match=True, keep_light=False, lock=False, feather_div=80):
    """Paste each generated crop back at its frame's square, only inside the mask (edge feathered by side/80).

    color_match: a video model hands the lower face back ~5 L darker than the source. ONE LAB mean/std transfer
    is measured inside the mask on the first 3 masked frames (the mouth usually still closed there, so both show
    the same face) and held for the whole clip; a per-frame or ring fit only halved the seam (MPI-538 runs.md).
    With a zooming crop, frames whose face is under half its largest size are skipped as the reference: a tiny
    blurry face graded the rest of the clip lighter.
    keep_light: instead of that one grade, each frame keeps the SOURCE's light and colour and takes only the
    render's detail: blur(source) + (render - blur(render)), blur sigma = side/32. One grade cannot follow a face
    walking from white light into blue, nor keep a coloured rim on one side of it (Video Detailer, MPI-557).
    Wins over color_match.
    lock: before that, each frame's render is zoomed and moved so its face sits on the source's (_lock).
    feather_div: the mask's edge is blurred by side/feather_div (80 = a 2-3 px edge, Lip Sync's). The Video Detailer
    uses ~24, about half the mask's grow, so the edge fades across the grown band instead of cutting through rain
    and hair the render redrew differently.
    Frame counts may differ (a video model rounds its length): the shortest wins."""
    src = images[..., :3].float().cpu()
    p = Paster(generated, mask, info, src.shape[0], color_match, keep_light, lock, feather_div,
               lambda i: src[i:i + 1])
    out = src[:p.n].clone()
    for i in range(p.n):
        p.paste(i, out[i])
    return out.clamp_(0.0, 1.0)


class Paster:
    """track_paste one frame at a time, so a node can paste a clip read from its file a chunk at a time and never
    hold it whole (MPI-1829). source(i) -> frame i, [1, H, W, 3] float: only read for the colour match's few
    reference frames, before any frame is pasted. paste(i, frame) works on frame [H, W, 3] in place."""

    def __init__(self, generated, mask, info, n_src, color_match=True, keep_light=False, lock=False, feather_div=80,
                 source=None):
        self.gen = generated[..., :3].float().cpu()
        self.mk = (mask if mask.dim() == 3 else mask.unsqueeze(0)).float().cpu()
        self.sides, self.org = info["sides"], info["origins"]
        self.keep_light, self.lock, self.feather_div = keep_light, lock, feather_div
        mk_n = self.mk.shape[0] if self.mk.shape[0] > 1 else self.gen.shape[0]
        self.n = n = min(n_src, self.gen.shape[0], mk_n, len(self.sides))
        self.on = [bool(self._mb(i).any()) for i in range(n)]
        self.grade = None
        if color_match and not keep_light and any(self.on):
            sides, org = self.sides, self.org
            big = max(sides[i] for i in range(n) if self.on[i])
            ref = [i for i in range(n) if self.on[i] and sides[i] >= big / 2][:_GRADE_FRAMES]
            st = []
            for i in ref:
                x, y, s = org[i][0], org[i][1], int(sides[i])
                mb = self._mb(i)
                a = rgb_to_lab(self._gc(i))[mb]
                b = rgb_to_lab(source(i)[0, y:y + s, x:x + s, :3].float().cpu())[mb]
                st.append(torch.stack([a.mean(0), a.std(0), b.mean(0), b.std(0)]))
            mg, sg, ms, ss = torch.stack(st).mean(0)
            self.grade = (mg, (ss / sg.clamp_min(1e-3)).clamp(0.8, 1.25), ms)

    def _gc(self, i):
        s = int(self.sides[i])
        return F.interpolate(self.gen[i].movedim(-1, 0)[None], size=(s, s), mode="bicubic", align_corners=False,
                             antialias=True)[0].movedim(0, -1).clamp(0, 1)

    def _mb(self, i):
        s = int(self.sides[i])
        mi = self.mk[min(i, self.mk.shape[0] - 1)]
        return F.interpolate(mi[None, None], size=(s, s), mode="bilinear", align_corners=False)[0, 0] > 0.5

    def paste(self, i, frame):
        if i >= self.n or not self.on[i]:
            return frame
        x, y, s = self.org[i][0], self.org[i][1], int(self.sides[i])
        gi, mb = self._gc(i), self._mb(i)
        if self.grade is not None:
            mg, k, ms = self.grade
            gi = lab_to_rgb((rgb_to_lab(gi) - mg) * k + ms)
        if self.lock:
            fit = _lock(frame[y:y + s, x:x + s], gi, mb)
            if fit is not None:
                gi = _warp(gi, *fit).clamp(0, 1)
        if self.keep_light:
            sigma = max(1.0, s / 32)
            gi = (_blur_rgb(frame[y:y + s, x:x + s], sigma) + gi - _blur_rgb(gi, sigma)).clamp(0, 1)
        m = _blur(mb.float(), max(2.0, s / self.feather_div))[..., None]
        frame[y:y + s, x:x + s] = gi * m + frame[y:y + s, x:x + s] * (1 - m)
        return frame


class MpiFaceTrackCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The video frames."}),
                "face_mask": ("MASK", {"tooltip": "One tracked face per frame (SAM3 'face', one object)."}),
                "size": ("INT", {"default": 512, "min": 256, "max": 1536, "step": 64, "tooltip": "Side of the square crop out."}),
                "zoom": ("BOOLEAN", {"default": True, "tooltip": "The square follows the face's size per frame, so a subject moving toward or away from the camera stays the same size in the crop. Off = one size for the whole clip."}),
                "scale": ("FLOAT", {"default": 1.9, "min": 1.2, "max": 4.0, "step": 0.05, "tooltip": "Square side = face size x this."}),
                "top_cut": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Where the mask starts, as a share of the way from the lips' top up to the face's top. 0.35 reaches the nose; about 0.1 is just above the lips (cartoon faces, whose big eyes sit low)."}),
                "hard_cut": ("BOOLEAN", {"default": False, "tooltip": "Re-cut the mask's top after it is grown, so it cannot reach the eyes."}),
            },
            "optional": {
                "mouth_mask": ("MASK", {"tooltip": "SAM3 'mouth, lips and jaw' (any number of objects): its pixels inside the face count as lips."}),
                "mouth_track": ("SAM3_TRACK_DATA", {"tooltip": "SAM3 'mouth, lips and jaw' track itself (wins over mouth_mask): the lips are picked object by object, so a whole-face or beard object is not taken for lips and lips below the face box still count."}),
                "face_track": ("SAM3_TRACK_DATA", {"tooltip": "SAM3 'face' track itself (wins over face_mask): the face is followed when SAM3 loses it and finds it again under a new object id, where face_mask's one object goes empty."}),
                "ear_track": ("SAM3_TRACK_DATA", {"tooltip": "SAM3 'ear' track: the ears beside the face are taken out of the mask (grown a little), so a face in profile keeps its own ear instead of a re-made one that moves."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", FACE_CROP, "MASK")
    RETURN_NAMES = ("crop", "mask", "crop_info", "lips_free")
    CATEGORY = "MpiNodes/ImgOps"
    DESCRIPTION = (
        "A square crop that follows a tracked face through a video (smoothed so it does not shake), scaled to one "
        "size, plus the lower-face mask in the same space: the face from a cut line down, plus the lips, grown, less "
        "the ears (ear_track). "
        "For re-making only the mouth of a clip (lipsync); MpiFaceTrackPaste puts the result back. lips_free: 1 "
        "everywhere but the lips (grown), the attention mask for source frames fed as guide keyframes."
    )
    FUNCTION = "doit"

    @staticmethod
    def _objects(track, n):
        """A SAM3 track's objects one frame at a time: frame -> (k, H, W) bool, or (n, 0, 8, 8) when it found nothing."""
        packed = track["packed_masks"]
        if packed is None:
            return torch.zeros(n, 0, 8, 8, dtype=torch.bool)
        packed = packed.cpu()  # bit-packed, small; the crop runs after MpiClearVram anyway
        from comfy.ldm.sam3.tracker import unpack_masks  # type: ignore  # ComfyUI only here, the core stays torch-only
        # one frame at a time: every object of a long clip at full size would not fit in RAM
        return lambda i: unpack_masks(packed[i:i + 1])[0].cpu()

    def doit(self, images, face_mask, size, zoom, scale, top_cut, hard_cut, mouth_mask=None, mouth_track=None,
             frames=None, src_size=None, face_track=None, ear_track=None):
        n = (images if images is not None else face_mask).shape[0]
        objects = self._objects(mouth_track, n) if mouth_track is not None else None
        faces = self._objects(face_track, n) if face_track is not None else None
        ears = self._objects(ear_track, n) if ear_track is not None else None
        return track_crop(images, face_mask, None if objects is not None else mouth_mask, size, zoom, scale, top_cut,
                          hard_cut, mouth_objects=objects, frames=frames, src_size=src_size, face_objects=faces,
                          ear_objects=ears)


class MpiFaceTrackPaste:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The same video frames MpiFaceTrackCrop cropped."}),
                "generated": ("IMAGE", {"tooltip": "The re-rendered crop frames."}),
                "mask": ("MASK", {"tooltip": "MpiFaceTrackCrop's mask: only this part of the crop is pasted."}),
                "crop_info": (FACE_CROP,),
                "color_match": ("BOOLEAN", {"default": True, "tooltip": "Grade the re-render to the source inside the mask, measured on the first masked frames."}),
            },
            "optional": {
                "keep_light": ("BOOLEAN", {"default": False, "tooltip": "Keep the source's light and colour on every frame and take only the re-render's detail (frequency separation, blur = side/32). For a face moving through changing or coloured light. Overrides color_match."}),
                "lock": ("BOOLEAN", {"default": False, "tooltip": "Per frame, zoom and move the re-render so its face sits exactly on the source's before pasting (cross-correlation of the detail inside the mask, zoom 0.95-1.05, up to 3 px; an unsure frame is left as it is). Stops a redrawn head shaking where the source's is steady."}),
                "feather_div": ("INT", {"default": 80, "min": 8, "max": 200, "step": 1, "tooltip": "The mask's edge is blurred by square side / this. 80 = a 2-3 px edge; ~24 fades it across the mask's grown band."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    CATEGORY = "MpiNodes/ImgOps"
    DESCRIPTION = (
        "Paste re-rendered face crops back into the full video at the squares MpiFaceTrackCrop cut, only inside "
        "its mask with a feathered edge, after one LAB colour match measured on the first masked frames. "
        "keep_light instead keeps the source's light on every frame and takes only the re-render's detail. "
        "lock puts each frame's redrawn face back on the source's; feather_div sets the edge's width. "
        "Mismatched frame counts keep the shortest."
    )
    FUNCTION = "doit"

    def doit(self, images, generated, mask, crop_info, color_match=True, keep_light=False, lock=False, feather_div=80):
        return (track_paste(images, generated, mask, crop_info, color_match, keep_light, lock, feather_div),)


def gated_level_db(waveform, rate):
    """Speech level of a (1, C, N) or (C, N) waveform in dBFS: the mean power of 400 ms blocks (75 % overlap) of the
    channel mix, gated as BS.1770 gates (absolute -70 dB, then 10 dB under the mean of what passed) so pauses and
    silence do not pull it down. No K-weighting: it only ever compares two speech tracks. None when nothing passes."""
    x = waveform.float().reshape(-1, waveform.shape[-1]).mean(0)
    blk, hop = max(1, int(0.4 * rate)), max(1, int(0.1 * rate))
    if x.numel() < blk:
        x = F.pad(x, (0, blk - x.numel()))
    p = x.unfold(0, blk, hop).pow(2).mean(1)
    p = p[p > 10 ** (-70 / 10)]
    if p.numel() == 0:
        return None
    p = p[p > p.mean() * 10 ** (-10 / 10)]
    return float(10 * torch.log10(p.mean()))


def match_loudness(audio, reference, reference_fallback=None, max_gain_db=20.0, peak_db=-1.0,
                   speech_floor_db=-35.0, no_speech_db=-23.0):
    """`audio` scaled so its speech level equals the first reference with speech in it; its peak then held at or
    under `peak_db`. A reference under `speech_floor_db` holds no speech (a silent clip's room noise passes the
    BS.1770 gate: Grantiz videoTrim_005 measures -45 dB, talking clips -15 to -28); with none, `no_speech_db`, a
    dialogue level (this meter reads ~2.6 dB under LUFS on speech: -23 lands ~-20 LUFS). Returns (audio, report)."""
    lvl = gated_level_db(audio["waveform"], audio["sample_rate"])
    if lvl is None:
        return audio, "unchanged: the audio is silent"
    ref, which = no_speech_db, "no speech in any reference: dialogue level"
    for name, r in (("reference", reference), ("reference_fallback", reference_fallback)):
        if r is not None and (rl := gated_level_db(r["waveform"], r["sample_rate"])) is not None and rl >= speech_floor_db:
            ref, which = rl, name
            break
    gain = max(-60.0, min(max_gain_db, ref - lvl))
    w = audio["waveform"] * 10 ** (gain / 20)
    peak = float(w.abs().max())
    limit = 10 ** (peak_db / 20)
    if peak > limit:
        w = w * (limit / peak)
        gain += 20 * float(np.log10(limit / peak))
    return {"waveform": w, "sample_rate": audio["sample_rate"]}, f"{lvl:.1f} dB -> {ref:.1f} dB ({which}), gain {gain:+.1f} dB"


class MpiAudioMatchLoudness:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The track to level (a generated voice)."}),
                "reference": ("AUDIO", {"tooltip": "The sound whose level to match (the source clip's own sound)."}),
            },
            "optional": {
                "reference_fallback": ("AUDIO", {"tooltip": "Used when the reference holds no speech (a silent clip, room noise only: the voice file)."}),
                "max_gain_db": ("FLOAT", {"default": 20.0, "min": 0.0, "max": 60.0, "step": 1.0, "tooltip": "Never raise by more than this."}),
                "peak_db": ("FLOAT", {"default": -1.0, "min": -20.0, "max": 0.0, "step": 0.5, "tooltip": "The peak is held at or under this after the gain."}),
            },
        }

    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    CATEGORY = "Mpi/Audio"
    DESCRIPTION = (
        "Scale a track so its speech level (gated mean power, pauses ignored) equals a reference's, then hold its "
        "peak under peak_db. A generated voice comes out at its model's own level, whatever the scene: LTX LipDub "
        "measured -6.5 to -16 LUFS against sources of -13 to -24. A reference with no speech in it (silent, or room "
        "noise under -35 dB) falls to reference_fallback; none with speech = a -23 dB (~-20 LUFS) dialogue level."
    )
    FUNCTION = "doit"

    def doit(self, audio, reference, reference_fallback=None, max_gain_db=20.0, peak_db=-1.0):
        return match_loudness(audio, reference, reference_fallback, max_gain_db, peak_db)

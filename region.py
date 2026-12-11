"""Region track (Cubric Studio MPI-557, Video Detailer region mode): keep ONE thing - a hand, a face, a prop - across
a clip from the user's click, when the clip holds several of them.

Why not SAM3's own tracker: on hands it took the top-scoring hand, not the clicked one, and lost a small fast hand
within 8 frames (bench D4q). What holds (bench D4 r4-r5): SAM3_Detect with "<thing>:N" on EVERY frame (plain
"<thing>" returns ONE detection per frame, ":N" up to N), then per frame the blob nearest the last position. Where
detection misses, the user clicks the thing on that frame (the seek bar) and the square slides straight between
known frames; a miss with no known frame on one side holds and is reported, so the app can ask for a click there.
The output square has ONE side for the whole clip: a crop that changes size between frames ghosts in LTX's
temporal chunks (bench D4k). Feed it to MpiFaceTrackCrop as face_mask (zoom off is not needed: its size is fixed).
PIXEL FOLLOW (optional `images`): where detection finds nothing near, the square follows the pixels from the frame
before, as DaVinci's tracker does - so a click where SAM3 lost the thing carries on from there (an anime writing hand
SAM3 never saw after f66 was followed from one click to the clip's end, and stopped where it was covered: bench
MPI-557 research/pixel-follow).
numpy + scipy + torch only, no ComfyUI import, so tests/test_region.py loads this file as it is."""
import json

import numpy as np  # type: ignore
import scipy.ndimage  # type: ignore
import torch  # type: ignore
import torch.nn.functional as F  # type: ignore

_SIDE_PERCENTILE = 90  # the square fits the thing at its large size, not one odd frame
_GATE = 0.55       # pixel follow: a match under this = the thing is hidden or gone, stop
_FAR_GATE = 0.75   # ...and a match beyond the near window must be this sure (a wide search finds look-alikes)
_DEFAULT_SIDE_DIV = 6   # nothing detected and no side given: the square is 1/6 of the short side (a hand at mid shot)
_DEFAULT_SIDE_MIN = 32
_LOST = 3  # missed frames in a row that lose the thing (the app's regionSections.js LOST_FRAMES cuts sections there too)
_BRIDGE = 12  # pixel-followed frames in a row a DETECTED thing may go unconfirmed before it counts as lost (0.5 s at 24)
_LUMA = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64)


def _ncc(win, tpl):
    """Normalised cross-correlation of tpl at every valid place in win (both 2-D float64): skimage match_template."""
    t = tpl - tpl.mean()
    tn = torch.sqrt((t * t).sum())
    k = t[None, None]
    ones = torch.ones_like(k)
    w = win[None, None]
    num = F.conv2d(w, k)[0, 0]
    s1 = F.conv2d(w, ones)[0, 0]
    s2 = F.conv2d(w * w, ones)[0, 0]
    den = torch.sqrt((s2 - s1 * s1 / t.numel()).clamp_min(0)) * tn
    return torch.where(den > 1e-6, num / den.clamp_min(1e-6), torch.zeros_like(num))


class _Follower:
    """Follows a small patch frame to frame. The patch is ~1/19 of the short side (40 px at 768): a bigger one is
    mostly the still background and sticks to it, a smaller one has too little texture (bench). Score = 0.7 x the
    previous frame's patch + 0.3 x the anchor's (the last click or detection), so it cannot drift far; NEAR window
    first, FAR (max_jump) only when nothing near holds, at a stricter gate."""

    def __init__(self, images, h, w, max_jump):
        self.images, self.h, self.w, self.max_jump = images, h, w, int(max_jump)
        self.side = int(min(max(round(min(h, w) / 19), 24), 64, h, w))
        self._cache = {}

    def lum(self, i):
        if i not in self._cache:
            if len(self._cache) > 2:  # only the frame before and this one are ever needed: a 2432x1408 clip is 27 MB a frame
                self._cache.pop(next(iter(self._cache)))
            y = self.images[i, ..., :3].to(torch.float64).cpu() @ _LUMA * 255.0
            if tuple(y.shape) != (self.h, self.w):
                y = F.interpolate(y[None, None], size=(self.h, self.w), mode="bilinear", align_corners=False)[0, 0]
            self._cache[i] = y
        return self._cache[i]

    def _box(self, x, y, r):
        half = self.side // 2
        x0, y0 = int(max(round(x) - r - half, 0)), int(max(round(y) - r - half, 0))
        x1, y1 = int(min(round(x) + r + half, self.w)), int(min(round(y) + r + half, self.h))
        return x0, y0, x1, y1

    def patch(self, i, x, y):
        s = self.side
        x0 = int(min(max(round(x) - s // 2, 0), self.w - s))
        y0 = int(min(max(round(y) - s // 2, 0), self.h - s))
        return self.lum(i)[y0:y0 + s, x0:x0 + s]

    def at_edge(self, x, y):
        """Its patch would be pushed in by the frame's border: the thing is leaving the frame (or has left)."""
        half = self.side / 2
        return x < half or y < half or x > self.w - half or y > self.h - half

    def follow(self, j, pj, i, anchor):
        """The thing at frame j sat at pj; where is it on frame i? anchor = (frame, (x, y)) of the last click or
        detection. Returns (x, y), or None (hidden, gone, or off the frame). A patch pushed in by the border is
        the still background beside the thing, which matches every frame: a hand that left at the bottom-right
        corner was "followed" there for 40 frames (Fabio's chalkboard clip, 2026-12-03), so the edge stops it."""
        if self.at_edge(*pj):
            return None
        prev, first = self.patch(j, *pj), self.patch(anchor[0], *anchor[1])
        img = self.lum(i)
        half = self.side // 2

        def best(r):
            x0, y0, x1, y1 = self._box(pj[0], pj[1], r)
            win = img[y0:y1, x0:x1]
            if win.shape[0] < self.side or win.shape[1] < self.side:
                return -1.0, None
            sc = 0.7 * _ncc(win, prev) + 0.3 * _ncc(win, first)
            k = int(torch.argmax(sc))
            iy, ix = divmod(k, sc.shape[1])
            return float(sc[iy, ix]), (float(x0 + ix + half), float(y0 + iy + half))

        s, p = best(half + self.max_jump // 4)
        if s < _GATE:
            s2, p2 = best(self.max_jump)
            if s2 >= _FAR_GATE:
                s, p = s2, p2
        return p if s >= _GATE else None


def _blobs(m, min_area):
    """Label one (H, W) bool frame ONCE. Returns [(id, cx, cy, side, box, own)] for blobs of at least min_area px:
    box = the blob's (row, col) slices, own = its pixels inside the box. Each blob is measured inside its own box:
    scipy's whole-frame sum + centre of mass took 98% of a 2432x1408 clip's 46 s, run again on every click (MPI-557)."""
    lab, k = scipy.ndimage.label(m)
    out = []
    for j, sl in enumerate(scipy.ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        own = lab[sl] == j
        ys, xs = np.nonzero(own)
        if len(ys) < min_area:
            continue
        side = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        out.append((j, float(xs.mean()) + sl[1].start, float(ys.mean()) + sl[0].start, int(side), sl, own))
    return out


def _parse_clicks(clicks, n, w, h):
    if isinstance(clicks, str):
        clicks = json.loads(clicks) if clicks.strip() else []
    out = {}
    for c in clicks:
        f, x, y = int(c.get("frame", 0)), float(c["x"]), float(c["y"])
        if not (0 <= f < n):
            raise ValueError(f"MpiRegionTrack: click on frame {f}, the clip has {n} frames")
        out[f] = (min(max(x, 0.0), w - 1.0), min(max(y, 0.0), h - 1.0))
    if not out:
        raise ValueError("MpiRegionTrack: no click - click the thing on one frame")
    return out


def _touches(c, h, w):
    """The blob reaches the frame's border."""
    rows, cols = c[4]
    return rows.start == 0 or cols.start == 0 or rows.stop >= h or cols.stop >= w


def region_track(masks, clicks, min_area=300, max_jump=120, smooth=5, images=None, side=0, lost=_LOST, bridge=_BRIDGE):
    """masks: (N, H, W) per-frame detections (SAM3_Detect "<thing>:N", union). clicks: [{"frame", "x", "y"}] in
    pixels of the frame (JSON string or list); the first one picks the thing, later ones fix frames where it was
    missed or the wrong one was taken, or restart tracking where it was lost. images: the clip (N, H, W, C) or None;
    with it, a frame with no detection near follows the pixels from the frame before (how "pixel"). side > 0: the
    square's side, as given (the app sends the Track pass's, so every section of one clip gets one size and a
    section with no detection still has one); 0 = measured from the detections. Returns (square (N, H, W) float,
    picked (N, H, W) float, report dict). report["frames"][i]["how"]: found | click | pixel | slide | held | none.
    report["held"] = frames to ask the user to click.

    DaVinci's rules (Fabio 2026-12-03): tracking runs FORWARD from the first click only (the frames before it are
    "none": not tracked, never redrawn). The thing is LOST after `lost` missed frames in a row, or at once when it
    leaves the frame, or when a thing the detection saw goes `bridge` frames followed by its pixels alone; once lost it
    stays lost - no detection or pixel re-finds it - until the user clicks it
    again. A thing the detection did not just place whole (a blob at the frame's border, a click with no blob under
    it, a frame followed by its pixels) never jumps to a detection farther than half its size: the hand that left
    at the bottom took the other hand 85 px away on the next frame."""
    m = (masks if masks.dim() == 3 else masks.unsqueeze(0)).float().cpu().numpy() > 0.5
    n, h, w = m.shape
    keys = _parse_clicks(clicks, n, w, h)
    cands = [_blobs(m[i], min_area) for i in range(n)]
    look = _Follower(images, h, w, max_jump) if images is not None and images.shape[0] >= n else None
    anchor = None  # (frame, (x, y)) of the last click or detection: pixel follow's reference
    # The thing's state between frames: its full size (the last blob that did not touch the border), tight (the
    # last frame was not a whole detection: a jump to a detection stays within half its size), missed frames in a
    # row, and gone (lost: only a click brings it back).
    size = float(side) if side > 0 else float(max(_DEFAULT_SIDE_MIN, min(h, w) // _DEFAULT_SIDE_DIV))
    tight, miss, gone = False, 0, False
    # Since the last click: did the detection ever place the thing, and pixel frames in a row since it last did.
    # A thing SAM3 can see that it has not confirmed for `bridge` frames is not what the pixels follow any more: a
    # hand that went behind a jacket was "followed" 70 frames down the jacket's edge at NCC 0.98 (Fabio's chalkboard
    # clip, f60-f130). A thing SAM3 never saw (a click with no blob: the anime hand) is followed as long as it holds.
    detected, run = False, 0

    pos = [None] * n       # (cx, cy) per known frame
    pick = [None] * n      # blob id picked on that frame (None = click with no blob under it, or a miss)
    how = ["held"] * n
    sides = []

    def place(c):
        """A blob placed on its frame: it updates the thing's size and border state."""
        nonlocal size, tight
        tight = _touches(c, h, w)
        if not tight:
            size = float(c[3])

    def out_of_frame(p):
        """More than half of the thing is past the border (its centre within a quarter of its size of it), or
        its pixel patch would be pushed in by the border."""
        d = min(p[0], p[1], w - 1 - p[0], h - 1 - p[1])
        return d < size / 4 or (look is not None and look.at_edge(*p))

    def at_click(i):
        nonlocal anchor, tight, miss, gone, detected, run
        x, y = keys[i]
        detected, run = False, 0
        tight, miss, gone = True, 0, False  # no blob under the click: it stays tight (place() clears it on a blob)
        r, q = int(round(y)), int(round(x))
        hit = [c for c in cands[i] if c[4][0].start <= r < c[4][0].stop and c[4][1].start <= q < c[4][1].stop
               and c[5][r - c[4][0].start, q - c[4][1].start]]
        if not hit and cands[i]:  # a click just beside the thing: the nearest blob within reach
            near = min(cands[i], key=lambda c: (c[1] - x) ** 2 + (c[2] - y) ** 2)
            if np.hypot(near[1] - x, near[2] - y) <= max_jump / 2:
                hit = [near]
        if hit:
            pick[i], pos[i] = hit[0][0], (hit[0][1], hit[0][2])
            sides.append(hit[0][3])
            place(hit[0])
            detected = True
        else:
            pos[i] = (x, y)
        how[i] = "click"
        anchor = (i, pos[i])

    def step(i, last):
        """Frame i, coming from frame i - 1."""
        nonlocal anchor, tight, miss, gone, detected, run
        if i in keys:
            at_click(i)
            return pos[i]
        if gone:
            return last
        if cands[i]:
            near = min(cands[i], key=lambda c: (c[1] - last[0]) ** 2 + (c[2] - last[1]) ** 2)
            d = np.hypot(near[1] - last[0], near[2] - last[1])
            if d <= max_jump and not (tight and d > size / 2):
                pick[i], pos[i], how[i] = near[0], (near[1], near[2]), "found"
                sides.append(near[3])
                place(near)
                anchor, miss, detected, run = (i, pos[i]), 0, True, 0
                return pos[i]
        # Nothing detected near: follow the pixels from the frame before, only while that one was placed (a click,
        # a detection or a followed frame).
        if look is not None and pos[i - 1] is not None and anchor is not None and not (detected and run >= bridge):
            p = look.follow(i - 1, pos[i - 1], i, anchor)
            if p is not None:
                pos[i], how[i], miss, tight, run = p, "pixel", 0, True, run + 1
                return pos[i]
        # A miss. Lost after `lost` in a row, or at once when the thing was leaving the frame.
        miss += 1
        if miss >= lost or (detected and run >= bridge) or (pos[i - 1] is not None and out_of_frame(pos[i - 1])):
            gone = True
        return last  # keep looking near the last known place

    first = min(keys)
    at_click(first)
    last = pos[first]
    for i in range(first + 1, n):
        last = step(i, last)
    for i in range(first):
        how[i] = "none"  # before the first click: not tracked (Fabio 2026-12-03, tracking runs from the click on)

    # Nothing detected anywhere (a face word on a hand, a thing SAM3 cannot name): the clicks still hold, the
    # pixels carry them on, and the square takes a default side; report["seen"] = False tells the app to say so.
    seen = bool(sides)
    if not seen and not side > 0:
        side = max(_DEFAULT_SIDE_MIN, min(h, w) // _DEFAULT_SIDE_DIV)
    known = [i for i in range(n) if pos[i] is not None]
    cent = np.zeros((n, 2))
    for i in range(n):
        if pos[i] is not None:
            cent[i] = pos[i]
            continue
        p = max((k for k in known if k < i), default=None)
        q = min((k for k in known if k > i), default=None)
        if p is not None and q is not None:
            t = (i - p) / (q - p)
            cent[i] = np.array(pos[p]) * (1 - t) + np.array(pos[q]) * t
            how[i] = "slide"
        else:
            cent[i] = pos[p if p is not None else q]

    # Centred window, shrunk at the clip's ends so it stays symmetric: a one-sided window there leaned toward
    # where the thing was going and left it at the crop's edge on frame 0 (bench D4w, a fast hand).
    r = max(0, int(smooth) // 2)
    sm = np.array([cent[i - min(r, i, n - 1 - i):i + min(r, i, n - 1 - i) + 1].mean(0) for i in range(n)])
    side = int(min(side if side > 0 else np.percentile(sides, _SIDE_PERCENTILE), w, h))
    square = torch.zeros(n, h, w)
    picked = torch.zeros(n, h, w)
    for i in range(n):
        x0 = int(min(max(round(sm[i, 0] - side / 2), 0), w - side))
        y0 = int(min(max(round(sm[i, 1] - side / 2), 0), h - side))
        square[i, y0:y0 + side, x0:x0 + side] = 1
        if pick[i] is not None:
            (sl, own), = [(c[4], c[5]) for c in cands[i] if c[0] == pick[i]]
            picked[i][sl] = torch.from_numpy(own).float()
    report = {
        "side": side,
        "seen": seen,
        "held": [i for i in range(n) if how[i] == "held"],
        "frames": [{"f": i, "x": round(float(sm[i, 0]), 1), "y": round(float(sm[i, 1]), 1), "how": how[i]} for i in range(n)],
    }
    return square, picked, report


def region_track_scaled(masks, clicks, min_area=300, max_jump=120, smooth=5, images=None, side=0, width=0, height=0):
    """region_track on masks (and images) that are a smaller copy of a width x height clip, with everything the user
    and the app see in the clip's own pixels: the clicks, side, min_area and max_jump come in at width x height and
    the report goes out at it. The square and picked masks stay at the small size: MpiFaceTrackCrop Video scales
    them up. Detection on a 4K clip held ~25 GB of full-size frames and masks through a whole render (MPI-1829).
    width/height 0, or the masks' own size = region_track as it is."""
    m = masks if masks.dim() == 3 else masks.unsqueeze(0)
    mh, mw = int(m.shape[1]), int(m.shape[2])
    if width <= 0 or height <= 0 or (width == mw and height == mh):
        return region_track(masks, clicks, min_area, max_jump, smooth, images, side)
    kx, ky = mw / width, mh / height
    if isinstance(clicks, str):
        clicks = json.loads(clicks) if clicks.strip() else []
    small = [{**c, "x": float(c["x"]) * kx, "y": float(c["y"]) * ky} for c in clicks]
    square, picked, report = region_track(
        masks, small, max(1, round(min_area * kx * ky)), max(8, round(max_jump * kx)), smooth, images,
        round(side * kx) if side > 0 else 0)
    report = {**report, "side": int(round(report["side"] / kx)), "frames": [
        {**f, "x": round(f["x"] / kx, 1), "y": round(f["y"] / ky, 1)} for f in report["frames"]]}
    return square, picked, report


class MpiRegionTrack:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK", {"tooltip": "Per-frame detections of the thing: SAM3 Detect with \"<thing>:N\" (e.g. hand:12) on every frame, union mask."}),
                "clicks": ("STRING", {"default": "", "multiline": True, "tooltip": "The user's clicks as JSON [{\"frame\": 0, \"x\": 572, \"y\": 563}, ...] in frame pixels. The first picks the thing; later ones fix frames where it was missed or the wrong one was taken."}),
                "min_area": ("INT", {"default": 300, "min": 1, "max": 100000, "tooltip": "Blobs smaller than this (px) are ignored: a stray finger tip anchored the square on the wrist (bench D4 r5)."}),
                "max_jump": ("INT", {"default": 120, "min": 8, "max": 4096, "tooltip": "Farthest (px) the thing may move between frames; a nearer detection than this or it counts as missed."}),
                "smooth": ("INT", {"default": 5, "min": 1, "max": 31, "tooltip": "Frames the square's centre is averaged over, so it does not shake."}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "The clip's frames. With them, a frame where the detection finds nothing near follows the pixels from the frame before (like DaVinci's tracker), until the thing is hidden or gone. Without them, such a frame slides or holds as before."}),
                "side": ("INT", {"default": 0, "min": 0, "max": 8192, "tooltip": "The square's side in px. 0 = measured from the detections. Give the whole clip's side when tracking a piece of it, so every piece gets one size and a piece with no detection still has one."}),
                "width": ("INT", {"default": 0, "min": 0, "max": 16384, "tooltip": "The clip's own width when masks/images are a smaller copy (Mpi Load Video max_side): clicks, side, min_area, max_jump and the report are then in the clip's pixels, the masks out stay small. 0 = the masks' size."}),
                "height": ("INT", {"default": 0, "min": 0, "max": 16384, "tooltip": "The clip's own height, with width."}),
            },
        }

    RETURN_TYPES = ("MASK", "MASK", "STRING")
    RETURN_NAMES = ("square", "picked", "report")
    CATEGORY = "MpiNodes/ImgOps"
    DESCRIPTION = (
        "Keeps ONE thing (a hand, a face, a prop) across a clip from the user's click, picking per frame the "
        "detection nearest the last one. Missed frames slide between known frames, or hold and are listed in the "
        "report so the user can click there. Out: a fixed-size square per frame (feed MpiFaceTrackCrop), the "
        "picked detection, and a JSON report (per frame: x, y, found / click / slide / held)."
    )
    FUNCTION = "doit"

    def doit(self, masks, clicks, min_area, max_jump, smooth, images=None, side=0, width=0, height=0):
        square, picked, report = region_track_scaled(masks, clicks, min_area, max_jump, smooth, images, side, width, height)
        return square, picked, json.dumps(report)

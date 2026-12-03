"""Region track (Cubric Studio MPI-557, Video Detailer region mode): keep ONE thing - a hand, a face, a prop - across
a clip from the user's click, when the clip holds several of them.

Why not SAM3's own tracker: on hands it took the top-scoring hand, not the clicked one, and lost a small fast hand
within 8 frames (bench D4q). What holds (bench D4 r4-r5): SAM3_Detect with "<thing>:N" on EVERY frame (plain
"<thing>" returns ONE detection per frame, ":N" up to N), then per frame the blob nearest the last position. Where
detection misses, the user clicks the thing on that frame (the seek bar) and the square slides straight between
known frames; a miss with no known frame on one side holds and is reported, so the app can ask for a click there.
The output square has ONE side for the whole clip: a crop that changes size between frames ghosts in LTX's
temporal chunks (bench D4k). Feed it to MpiFaceTrackCrop as face_mask (zoom off is not needed: its size is fixed).
numpy + scipy + torch only, no ComfyUI import, so tests/test_region.py loads this file as it is."""
import json

import numpy as np  # type: ignore
import scipy.ndimage  # type: ignore
import torch  # type: ignore

_SIDE_PERCENTILE = 90  # the square fits the thing at its large size, not one odd frame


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


def region_track(masks, clicks, min_area=300, max_jump=120, smooth=5):
    """masks: (N, H, W) per-frame detections (SAM3_Detect "<thing>:N", union). clicks: [{"frame", "x", "y"}] in
    pixels of the frame (JSON string or list); the first one picks the thing, later ones fix frames where it was
    missed or the wrong one was taken. Returns (square (N, H, W) float, picked (N, H, W) float, report dict).
    report["frames"][i]["how"]: found | click | slide | held. report["held"] = frames to ask the user to click."""
    m = (masks if masks.dim() == 3 else masks.unsqueeze(0)).float().cpu().numpy() > 0.5
    n, h, w = m.shape
    keys = _parse_clicks(clicks, n, w, h)
    cands = [_blobs(m[i], min_area) for i in range(n)]

    pos = [None] * n       # (cx, cy) per known frame
    pick = [None] * n      # blob id picked on that frame (None = click with no blob under it, or a miss)
    how = ["held"] * n
    sides = []

    def at_click(i):
        x, y = keys[i]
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
        else:
            pos[i] = (x, y)
        how[i] = "click"

    def step(i, last):
        if i in keys:
            at_click(i)
            return pos[i]
        if cands[i]:
            near = min(cands[i], key=lambda c: (c[1] - last[0]) ** 2 + (c[2] - last[1]) ** 2)
            if np.hypot(near[1] - last[0], near[2] - last[1]) <= max_jump:
                pick[i], pos[i], how[i] = near[0], (near[1], near[2]), "found"
                sides.append(near[3])
                return pos[i]
        return last  # a miss: keep looking near the last known place

    first = min(keys)
    at_click(first)
    last = pos[first]
    for i in range(first + 1, n):
        last = step(i, last)
    last = pos[first]
    for i in range(first - 1, -1, -1):
        last = step(i, last)

    if not sides:
        raise ValueError("MpiRegionTrack: nothing detected at the click - click on the thing itself, or check the words")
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
    side = int(min(np.percentile(sides, _SIDE_PERCENTILE), w, h))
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
        "held": [i for i in range(n) if how[i] == "held"],
        "frames": [{"f": i, "x": round(float(sm[i, 0]), 1), "y": round(float(sm[i, 1]), 1), "how": how[i]} for i in range(n)],
    }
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

    def doit(self, masks, clicks, min_area, max_jump, smooth):
        square, picked, report = region_track(masks, clicks, min_area, max_jump, smooth)
        return square, picked, json.dumps(report)

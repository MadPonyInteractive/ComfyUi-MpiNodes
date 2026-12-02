"""Measure a room from ONE picture (Cubric Studio MPI-1687, the camera stage's measure_picture).

MoGe gives a point map up to scale. The floor plane + "the camera is at eye level" fixes the scale and the frame:
origin = the floor under the camera, +Y = the camera's forward along the floor, +X = right, +Z = up, metres. Pure
numpy + PIL, no ComfyUI imports, so tests/ can load it alone. Ported from the T7 bench script (MPI-1571
research/t7/measure.py), which measured the cafe the camera stage was proven on.
"""
import numpy as np
from PIL import Image, ImageDraw

PLAN_CELL = 0.05   # metres per height-map cell
PLAN_PX = 4        # pixels per cell in the plan picture
PLAN_TOP = 2.3     # points above this (ceiling, hanging lamps) stay off the plan


def fit_floor(pts, K, eye=1.6, floor=None, seed=0):
    """Floor plane (RANSAC) + eye height -> the metric floor frame.

    pts: H x W x 3 MoGe points (OpenCV camera: x right, y down, z forward), non-finite where MoGe had none.
    K: 3x3 intrinsics, normalised (MoGe's) or in pixels. floor: a pixel box (u0, v0, u1, v1) of bare floor; None =
    the bottom quarter, WRONG when a counter or table fills it (cafe shot B: the counter top won).
    Returns (world H x W x 3 float32, NaN where unknown; info dict)."""
    ok = np.isfinite(pts).all(-1)
    H, W = ok.shape
    u0, v0, u1, v1 = [int(c) for c in floor] if floor else (0, int(H * 0.75), W, H)
    u0, u1 = max(0, min(u0, u1)), min(W, max(u0, u1))
    v0, v1 = max(0, min(v0, v1)), min(H, max(v0, v1))
    cand = pts[v0:v1, u0:u1][ok[v0:v1, u0:u1]]
    if len(cand) < 50:
        raise ValueError(f"the floor box ({u0},{v0},{u1},{v1}) holds {len(cand)} measured pixels; point it at bare floor")
    rng = np.random.default_rng(seed)
    best, bestn = None, -1
    tol = 0.01 * float(np.median(np.linalg.norm(cand, axis=1)))
    for _ in range(400):
        a, b, c = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        cnt = int((np.abs((cand - a) @ n) < tol).sum())
        if cnt > bestn:
            best, bestn = (n, a), cnt
    n, a = best
    d = -float(n @ a)                                            # plane: n.p + d = 0
    if d < 0:
        n, d = -n, -d                                            # the camera (origin) on the + side = up
    s = eye / d                                                  # d = the camera height in MoGe units
    up = n
    fwd = np.array([0, 0, 1.0]) - up * up[2]
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    rel = (pts + up * d) * s                                     # from the floor under the camera, metres
    world = np.stack([rel @ right, rel @ fwd, rel @ up], -1).astype(np.float32)
    world[~ok] = np.nan
    fx = float(K[0, 0])
    fov = 2 * np.degrees(np.arctan(0.5 / fx)) if fx < 10 else 2 * np.degrees(np.arctan(W / 2 / fx))
    info = {
        "width": W, "height": H, "eye": float(eye),
        "fov": round(float(fov), 2),
        "tilt": round(float(np.degrees(np.arcsin(np.clip(up[2], -1, 1)))), 2),   # - = looks down
        "floor_box": [u0, v0, u1, v1],
        "floor_fit": round(bestn / len(cand), 3),                 # share of the box's pixels on the plane
    }
    return world, info


def height_map(world):
    """Top-down map of the measured points: colour = the highest point in each 5 cm cell (blue 0, green 1, yellow
    2, red 3 m; white = nothing seen), a 1 m grid labelled in metres, the camera as a black arrow at the origin.
    Returns (PIL RGB image, extent {x: [x0, x1], y: [y0, y1], cell, px})."""
    p = world[np.isfinite(world).all(-1)]
    p = p[(p[:, 2] > 0.05) & (p[:, 2] < PLAN_TOP)]                 # skip the floor, ceiling and hanging lamps
    if len(p) < 10:
        p = np.zeros((1, 3), np.float32)
    cell = PLAN_CELL
    x0, x1 = np.percentile(p[:, 0], [0.5, 99.5]) + [-0.5, 0.5]
    y0, y1 = 0.0, float(np.percentile(p[:, 1], 99.5)) + 0.5
    x0, x1 = min(float(x0), -1.0), max(float(x1), 1.0)
    y1 = max(y1, 1.0)
    gw, gh = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1
    hm = np.zeros((gh, gw), np.float32)
    ix = ((p[:, 0] - x0) / cell).astype(int)
    iy = (gh - 1 - ((p[:, 1] - y0) / cell)).astype(int)
    keep = (ix >= 0) & (ix < gw) & (iy >= 0) & (iy < gh)
    np.maximum.at(hm, (iy[keep], ix[keep]), p[keep, 2])
    t = np.clip(hm / 3.0, 0, 1)
    rgb = np.stack([np.clip(2 * t - 0.6, 0, 1), np.clip(1.6 * t, 0, 1) * (t < 0.85) + (t >= 0.85) * 0.3,
                    np.clip(0.8 - 1.6 * t, 0, 1)], -1)
    rgb[hm == 0] = 1.0
    k = PLAN_PX
    img = Image.fromarray((rgb * 255).astype(np.uint8)).resize((gw * k, gh * k), Image.NEAREST)
    dr = ImageDraw.Draw(img)
    for m in range(int(np.ceil(x0)), int(x1) + 1):
        X = (m - x0) / cell * k
        dr.line([(X, 0), (X, gh * k)], fill=(200, 200, 200) if m else (90, 90, 90))
        dr.text((X + 2, gh * k - 12), f"{m}", fill=(0, 0, 0))
    for m in range(0, int(y1) + 1):
        Y = (gh - 1 - (m - y0) / cell) * k
        dr.line([(0, Y), (gw * k, Y)], fill=(200, 200, 200))
        dr.text((2, Y - 12), f"{m} m", fill=(0, 0, 0))
    cx, cy = (0 - x0) / cell * k, (gh - 1 - (0 - y0) / cell) * k
    dr.polygon([(cx, cy - 14), (cx - 8, cy + 6), (cx + 8, cy + 6)], fill=(0, 0, 0))
    return img, {"x": [round(x0, 3), round(x1, 3)], "y": [round(y0, 3), round(y1, 3)], "cell": cell, "px": k}

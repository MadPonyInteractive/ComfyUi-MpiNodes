"""Which frames of a clip are new pictures, and when each really happened (Cubric Studio MPI-1613).

Plain numpy, no torch and no ComfyUI, so tests load it alone. Cubric Studio runs the same rule in its
server (services/videoCadence.js) to decide whether a clip needs MpiRepairCadence at all.

A frame is NEW when its mean absolute grey difference from the frame before is more than 1/6 of the
clip's median MOVING step (the median of the steps above the median: when more than half the frames
are repeats, a plain median lands on the noise floor). Each picture then has an on-screen
length in the clip's shortest frame interval (`base`).

Verdict:
  clean    stutter share < 0.20, or a regular pattern of ONE length (every picture held 2 =
           animation on twos, deliberate)
  padded   a regular MIX that repeats every 2-6 pictures (24 fps film in a 30 fps file: 1-1-1-2)
  stutter  stutter share >= 0.20 with irregular holds (a screen recorder, a call, a phone dropping
           frames)
Stutter share = the time spent on pictures held 1.5-5.5 intervals. Longer is a pause, not stutter.

Measured on 29 clips (Cubric Studio docs/research/flows/video-input-repair/README.md): clean clips
score at most 0.17, stuttering ones at least 0.69.
"""
import numpy as np

SHORT_HOLD = (1.5, 5.5)
STUTTER_SHARE = 0.20


def new_pictures(steps):
    """steps[i] = mean |frame i+1 - frame i| (grey). Returns a bool mask over the frames (len(steps) + 1)."""
    d = np.asarray(steps, dtype=np.float64)
    if len(d) == 0:
        return np.ones(1, dtype=bool)
    # Strictly above the median: a lossless recording repeats pictures EXACTLY, and with more than
    # half the steps tied at one value, ">=" would keep them all and the bar would sink to the repeats.
    upper = d[d > np.median(d)]
    med = float(np.median(upper)) if len(upper) else float(np.median(d))
    return np.concatenate([[True], d > med / 6.0])


def analyse(steps, times):
    """steps: per-frame grey differences; times: each frame's timestamp in seconds (display order).

    Returns {verdict, base, new (mask), pic_times (re-timed, seconds from the first frame),
    duration, stutter_share, pause_share, real_fps}.
    """
    t = np.asarray(times, dtype=np.float64)
    n = min(len(t), len(steps) + 1)
    t = t[:n] - t[0]
    new = new_pictures(steps[: n - 1])[:n]
    base = float(np.percentile(np.diff(t), 10)) if n > 1 else 1.0 / 24
    base = base if base > 0 else 1.0 / 24
    duration = float(t[-1] + base)
    pt = t[new]
    dur = np.diff(np.concatenate([pt, [duration]])) / base
    total = float(dur.sum()) or 1.0
    short = (dur > SHORT_HOLD[0]) & (dur <= SHORT_HOLD[1])
    stutter_share = float(dur[short].sum() / total)
    pause_share = float(dur[dur > SHORT_HOLD[1]].sum() / total)
    q = np.clip(np.round(dur[:-1]), 1, 6)  # the last picture's length is cut by the clip's end
    regular = bool(len(q) >= 8 and any(np.mean(q[p:] == q[:-p]) >= 0.9 for p in range(1, 7)))
    uniform = bool(len(q) and np.unique(q, return_counts=True)[1].max() >= 0.9 * len(q))
    if stutter_share < STUTTER_SHARE or (regular and uniform):
        verdict = "clean"
    elif regular:
        verdict = "padded"
    else:
        verdict = "stutter"
    if verdict == "padded" and len(pt) > 1:
        # A steady rate stuffed into a bigger container: one picture after another, evenly spaced; the
        # first-appearance times are only quantised to the container's frames (each up to one frame
        # late, whatever the pulldown's phase). The fitted step, anchored at the first frame, puts every
        # output frame of the same rate ON a picture, so nothing is invented; the pictures move by less
        # than one container frame against the sound, as a plain rate conversion moves them.
        k = np.arange(len(pt))
        pic_times = np.polyfit(k, pt, 1)[0] * k
    else:
        # Stutter: each picture at the time it first appears (measured against the original 24 fps
        # footage: 18 ms mean error, against 30 ms for even spacing). Clean: the frames' own times.
        pic_times = pt
    return {
        "verdict": verdict, "base": base, "new": new, "pic_times": np.asarray(pic_times, dtype=np.float64),
        "duration": duration, "stutter_share": stutter_share, "pause_share": pause_share,
        "real_fps": float(new.sum() / duration) if duration else 0.0,
    }


def cut_gaps(new, times, cuts, tolerance=0.1):
    """The picture gaps that cross a cut: {k} where picture k ends one shot and picture k+1 starts the next.

    new: the new-picture mask from analyse; times: the frames' own timestamps (the same seconds as the
    decode's pts, NOT shifted to the first frame); cuts: the first frame of each new shot, in those seconds
    (Cubric Studio's findCuts `at`, services/videoCuts.js: the one cut finder, so this module keeps none).
    A cut more than `tolerance` from every frame is not this clip's and is skipped.
    """
    t = np.asarray(times, dtype=np.float64)[: len(new)]
    pic_frames = np.flatnonzero(new)
    gaps = set()
    for c in cuts:
        i = int(np.argmin(np.abs(t - c))) if len(t) else 0
        if not len(t) or abs(t[i] - c) > tolerance:
            continue
        k = int(np.searchsorted(pic_frames, i, side="left"))  # the new shot's first picture: at frame i or after
        if 0 < k < len(pic_frames):
            gaps.add(k - 1)
    return gaps


def plan_output(pic_times, duration, fps, snap=0.05, cut_gaps=()):
    """For each output frame n (time n / fps): (k, s) = between pictures k and k+1, at fraction s.

    s within `snap` of 0 or 1 is snapped to the picture itself, so a padded clip's frames come back
    exactly and no network call is spent on a 2 ms difference.

    A gap in `cut_gaps` crosses a cut: nothing is made there (a blend would be half one shot, half the
    next). The old shot's last picture holds until the new shot's first picture appears, as in the source.
    """
    pt = np.asarray(pic_times, dtype=np.float64)
    count = max(int(round(duration * fps)), 1)
    out = []
    for n in range(count):
        t = n / fps
        # 0.1 ms: ffmpeg prints pts_time to 6 decimals, so a picture ON an output frame (8.666667 against
        # 208 / 24) reads a hair late; at a cut that held the old shot one frame too long (MPI-1769)
        k = int(np.searchsorted(pt, t + 1e-4, side="right") - 1)
        k = max(k, 0)
        if k >= len(pt) - 1:
            out.append((len(pt) - 1, 0.0))
            continue
        if k in cut_gaps:
            out.append((k, 0.0))
            continue
        s = float((t - pt[k]) / (pt[k + 1] - pt[k]))
        if s <= snap:
            out.append((k, 0.0))
        elif s >= 1 - snap:
            out.append((k + 1, 0.0))
        else:
            out.append((k, s))
    return out

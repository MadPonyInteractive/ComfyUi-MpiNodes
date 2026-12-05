"""Checks for MpiRepairCadence and its rule, rife/cadence.py (Cubric Studio MPI-1613).

- the rule: a recorder's random holds and a variable-rate phone clip read "stutter"; film padded into
  a 30 fps file reads "padded"; a pause, animation on twos and a clean clip read "clean";
- a padded clip comes back frame for frame (nothing invented);
- a stuttering clip comes back with a new picture on every frame, closer to the real motion than the
  clip as recorded, its length and sound kept.

Needs the bench ComfyUI and rife47 (shares tests/test_upscale_video.py's setup). Runs on the CPU. Run with:

    G:/ComfyUi/python_embeded/python.exe tests/test_repair_cadence.py
"""
import importlib
import os
import random
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_upscale_video as t  # noqa: E402  (the bench setup: folder_paths, the pack as a package)

FFMPEG, WORK, video, vs_mod = t.FFMPEG, t.WORK, t.video, t.vs_mod
cadence = importlib.import_module("mpinodes.rife.cadence")
W, H = 128, 64


# ---- the rule, on numbers ----

def _steps(holds):
    """Per-frame steps for pictures held `holds` frames each: a change, then repeats (compression noise)."""
    s = []
    for h in holds:
        s += [6.0] + [0.15] * (h - 1)
    return np.array(s[1:])  # step i = frame i+1 vs frame i; the first frame has no step


def _verdict(holds, fps=30.0):
    return cadence.analyse(_steps(holds), np.arange(sum(holds)) / fps)["verdict"]


def test_rule_verdicts():
    rng = random.Random(1613)
    assert _verdict([rng.choice([1, 2, 2, 3, 3, 4]) for _ in range(50)]) == "stutter"
    assert _verdict([1, 1, 1, 2] * 15) == "padded"
    assert _verdict([2] * 50, fps=24) == "clean"                      # animation on twos
    assert _verdict([1] * 40 + [30] + [1] * 40, fps=24) == "clean"    # a pause
    assert _verdict([1] * 100, fps=24) == "clean"
    assert _verdict([1] * 90 + [2] * 8, fps=24) == "clean"            # a repeat now and then
    # variable rate: every frame new, but ~45% of the timestamps missing
    keep = [0] + [i for i in range(1, 120) if rng.random() > 0.45]
    a = cadence.analyse(np.full(len(keep) - 1, 6.0), np.array(keep) / 24.0)
    assert a["verdict"] == "stutter", a["verdict"]


def test_padded_plan_lands_on_pictures():
    a = cadence.analyse(_steps([1, 1, 1, 2] * 15), np.arange(75) / 30.0)
    plan = cadence.plan_output(a["pic_times"], a["duration"], 24.0)
    assert len(plan) == 60, len(plan)
    assert all(s == 0 and k == n for n, (k, s) in enumerate(plan)), plan[:10]


def test_no_blend_across_a_cut():
    # stutter, cut at the first frame of picture 20 (frame index = sum of the first 20 holds)
    rng = random.Random(1769)
    holds = [rng.choice([1, 2, 2, 3, 3, 4]) for _ in range(40)]
    times = np.arange(sum(holds)) / 30.0 + 0.5           # a non-zero first pts: cut times are the clip's own
    a = cadence.analyse(_steps(holds), times)
    cut_frame = sum(holds[:20])
    gaps = cadence.cut_gaps(a["new"], times, [times[cut_frame]])
    assert gaps == {19}, gaps
    assert cadence.cut_gaps(a["new"], times, [times[cut_frame] + 0.01]) == {19}   # rounded to ms by findCuts
    assert cadence.cut_gaps(a["new"], times, [99.0, 0.5]) == set()                # off the clip; the first frame
    plan = cadence.plan_output(a["pic_times"], a["duration"], 24.0, cut_gaps=gaps)
    free = cadence.plan_output(a["pic_times"], a["duration"], 24.0)
    across = [n for n, (k, s) in enumerate(free) if k == 19 and s > 0]
    assert across, "the gap before the cut should have had a made frame"
    for n in across:
        assert plan[n] == (19, 0.0), (n, plan[n])                                  # the old shot holds
    assert [p for n, p in enumerate(plan) if n not in across] == [p for n, p in enumerate(free) if n not in across]
    # a cut ON an output frame, its time printed to 6 decimals as ffmpeg does: that frame is the new shot
    pt = np.array([0.0, 8.6, 8.666667, 9.0])
    plan = cadence.plan_output(pt, 9.5, 24.0, cut_gaps={1})
    assert plan[208] == (2, 0.0) and plan[207] == (1, 0.0), plan[206:210]


# ---- the node, on clips ----

def truth_frames(seconds=2, fps=24):
    """The real motion: one blurred noise texture panning right 2 px a frame (camera-like; nothing that only
    jumps, like testsrc2's frame counter, which no interpolator can blend). Sliced in numpy: ffmpeg's
    loop + crop chain repeated a frame now and then, which the rule rightly reads as a missing picture."""
    n = int(seconds * fps)
    raw = subprocess.run([FFMPEG, "-f", "lavfi", "-i", f"nullsrc=s={W + 2 * n}x{H},geq=lum=random(1)*255:cb=128:cr=128,gblur=sigma=3",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    tex = np.frombuffer(raw, np.uint8).reshape(H, W + 2 * n, 3)
    return np.stack([tex[:, 2 * i: 2 * i + W] for i in range(n)])


def write_clip(name, frames, fps, seconds):
    """frames at a fixed fps, with a sine track as long as the clip."""
    path = os.path.join(WORK, name)
    p = subprocess.Popen([FFMPEG, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                          "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
                          "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path],
                         stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    return name


def decode(path):
    _, w, h, _ = vs_mod.probe("test", path)
    frames, _ = video._decode_frames(FFMPEG, path, w, h)
    return (frames.numpy() * 255).round().astype(np.float32)


def run(name, cuts=""):
    import json
    rc = importlib.import_module("mpinodes.rife.repair")
    t.folder_paths.add_model_folder_path("rife", f"{t.COMFY}/models/rife")
    res = rc.MpiRepairCadence().run("rife47.pth", "None", fps=24.0, string=name, cuts=cuts)
    return res["result"][0], json.loads(res["result"][1])


def test_padded_comes_back_exactly():
    truth = truth_frames()
    padded = [truth[min(int(j * 24 / 30), len(truth) - 1)] for j in range(60)]  # 24 in 30: 1-1-1-2
    name = write_clip("padded.mp4", np.stack(padded), 30, 2)
    out, rep = run(name)
    assert rep["verdict"] == "padded" and rep["made"] == 0, rep
    got = decode(out)
    assert len(got) == 48, len(got)
    # each output frame IS its original (nearest of all 48), nothing blended in between; the levels
    # lost on the way are the second x264 encode of a tiny, very detailed test pattern
    nearest = [int(np.argmin([np.abs(g - x).mean() for x in truth.astype(np.float32)])) for g in got]
    assert nearest == list(range(48)), nearest


def test_stutter_is_repaired():
    rng = random.Random(7)
    truth = truth_frames()
    rec, j = [], 0
    while j < 60:  # a 30 fps recorder that only catches a new picture every 1-4 frames
        hold = rng.choice([1, 2, 2, 3, 3, 4])
        rec += [truth[min(int(j * 24 / 30), len(truth) - 1)]] * hold
        j += hold
    name = write_clip("stutter.mp4", np.stack(rec[:60]), 30, 2)
    out, rep = run(name)
    assert rep["verdict"] == "stutter" and rep["made"] > 0, rep
    w, h, fps, n, audio_s, has_audio = t.mp4_facts(out)
    assert (w, h, n) == (W, H, 48) and abs(fps - 24) < 0.01, (w, h, n, fps)
    assert has_audio and abs(audio_s - 2.0) < 0.1, audio_s
    got = decode(out)
    # every output frame up to the last picture is a new picture (after it there is nothing to move to:
    # the recording's own last picture is held to the end, and so is the repair's)
    rc = importlib.import_module("mpinodes.rife.repair")
    last = cadence.analyse(*rc.measure(FFMPEG, os.path.join(WORK, name)))["pic_times"][-1]
    steps = np.abs(np.diff(got, axis=0)).mean(axis=(1, 2, 3))
    moving = steps[: int(np.floor(last * 24))]
    assert len(moving) > 40 and (moving > 0.5).all(), (len(moving), moving.min())
    # closer to the real motion than the recording as the Flow would have read it (fps=24 conversion)
    naive = subprocess.run([FFMPEG, "-i", os.path.join(WORK, name), "-vf", "fps=24", "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    naive = np.frombuffer(naive, np.uint8).reshape(-1, H, W, 3).astype(np.float32)[:48]
    e_rep = np.abs(got - truth[:48]).mean()
    e_naive = np.abs(naive - truth[:len(naive)]).mean()
    assert e_rep < 0.75 * e_naive, (e_rep, e_naive)
    print(f"   stutter: repaired {e_rep:.2f} vs as recorded {e_naive:.2f} (mean abs error to the real frames)")


def test_stutter_cut_is_kept():
    """A stuttering clip with a hard cut: given the cut, no output frame blends the two shots (MPI-1769)."""
    rng = random.Random(1769)
    a = truth_frames()
    b = 255 - a  # the next shot: same motion, opposite picture, so a 50/50 blend of the two is flat grey
    rec, j, cut = [], 0, None
    while j < 60:
        hold = rng.choice([1, 2, 2, 3, 3, 4])
        if cut is None and j >= 30:
            cut = j  # the next shot starts on a new picture
        shot = b if cut is not None else a
        rec += [shot[min(int(j * 24 / 30), len(a) - 1)]] * hold
        j += hold
    name = write_clip("stutter_cut.mp4", np.stack(rec[:60]), 30, 2)
    rc = importlib.import_module("mpinodes.rife.repair")
    steps, times = rc.measure(FFMPEG, os.path.join(WORK, name))
    an = cadence.analyse(steps, times)
    gaps = cadence.cut_gaps(an["new"], times, [times[cut]])
    plan = cadence.plan_output(an["pic_times"], an["duration"], 24.0)
    in_gap = [n for n, (k, s) in enumerate(plan) if k in gaps and s > 0]
    assert in_gap, "the test clip should have an output frame between the two shots"
    shots = np.concatenate([a, b]).astype(np.float32)

    def error(f, frames):  # mean abs error to the nearest of `frames`
        return min(float(np.abs(f - x).mean()) for x in frames)

    out, rep = run(name)
    assert rep["verdict"] == "stutter" and rep["cuts"] == 0, rep
    got = decode(out)
    # without the cut, RIFE makes a frame that is neither shot (warped half-way from one to the other)
    assert max(error(got[n], shots) for n in in_gap) > 4.0, [error(got[n], shots) for n in in_gap]
    out, rep = run(name, cuts=f"{times[cut]:.3f}")
    assert rep["cuts"] == 1, rep
    got = decode(out)
    # with it, each of those frames IS the old shot's last picture (x264's levels aside)
    last_a = rec[cut - 1].astype(np.float32)
    assert all(error(got[n], [last_a]) < 3.0 for n in in_gap), [error(got[n], [last_a]) for n in in_gap]


if __name__ == "__main__":
    try:
        for name, fn in list(globals().items()):
            if name.startswith("test_") and callable(fn):
                fn()
                print(f"ok {name}")
    finally:
        shutil.rmtree(WORK, ignore_errors=True)

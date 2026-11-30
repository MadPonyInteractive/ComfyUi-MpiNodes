"""CPU checks for region.py (MpiRegionTrack) on small synthetic detections. No ComfyUI, no GPU.
Run with the engine's python:

    G:/ComfyUi/python_embeded/python.exe tests/test_region.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from region import MpiRegionTrack, region_track  # noqa: E402

N, H, W = 12, 200, 300


def _two_hands(miss=(), drop_a=()):
    """Hand A (20x20) walks right from x=60, hand B (30x30) stands at x=200. `miss`: frames with no detection at
    all; `drop_a`: frames where only A is missing (B is still detected)."""
    m = torch.zeros(N, H, W)
    for i in range(N):
        if i in miss:
            continue
        if i not in drop_a:
            m[i, 90:110, 50 + 5 * i:70 + 5 * i] = 1
        m[i, 85:115, 185:215] = 1
    return m


def _centre(sq, i):
    ys, xs = torch.nonzero(sq[i], as_tuple=True)
    return float(xs.float().mean()), float(ys.float().mean())


def test_follows_the_clicked_hand_not_the_bigger_one():
    sq, picked, rep = region_track(_two_hands(), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1)
    for i in range(N):
        x, _ = _centre(sq, i)
        assert abs(x - (59.5 + 5 * i)) <= 1, (i, x)
        assert picked[i, 100, 60 + 5 * i] == 1 and picked[i, 100, 200] == 0
    assert all(f["how"] in ("click", "found") for f in rep["frames"]) and rep["held"] == []


def test_square_keeps_one_size():
    sq, _, rep = region_track(_two_hands(), [{"frame": 0, "x": 60, "y": 100}], min_area=50)
    sides = {int(sq[i].sum().sqrt()) for i in range(N)}
    assert sides == {rep["side"]} and rep["side"] == 20


def test_smoothing_does_not_lag_at_the_clip_ends():
    """Hand A moves 5 px a frame: a one-sided window on frame 0 would put the square ahead of it."""
    sq, _, _ = region_track(_two_hands(), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=5)
    assert abs(_centre(sq, 0)[0] - 59.5) <= 1 and abs(_centre(sq, N - 1)[0] - (59.5 + 5 * (N - 1))) <= 1


def test_missed_frames_slide_between_known_ones():
    sq, _, rep = region_track(_two_hands(miss=(4, 5, 6)), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1)
    assert [rep["frames"][i]["how"] for i in (4, 5, 6)] == ["slide"] * 3
    x5, _ = _centre(sq, 5)
    assert abs(x5 - 84.5) <= 1, x5  # halfway between frame 3 (74.5) and frame 7 (94.5)


def test_trailing_miss_holds_and_is_reported():
    sq, _, rep = region_track(_two_hands(miss=(10, 11)), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1)
    assert rep["held"] == [10, 11]
    assert abs(_centre(sq, 11)[0] - 104.5) <= 1  # frame 9's place


def test_a_far_other_hand_is_not_taken_on_a_miss():
    """A missing, B still detected but 100+ px away: beyond max_jump, so it is a miss, never B."""
    _, picked, rep = region_track(_two_hands(drop_a=(3,)), [{"frame": 0, "x": 60, "y": 100}],
                                  min_area=50, max_jump=60, smooth=1)
    assert rep["frames"][3]["how"] == "slide" and picked[3].sum() == 0


def test_a_later_click_fixes_a_frame():
    m = _two_hands(miss=range(6, N))
    _, _, rep = region_track(m, [{"frame": 0, "x": 60, "y": 100}, {"frame": 11, "x": 120, "y": 100}], min_area=50, smooth=1)
    assert rep["held"] == [] and rep["frames"][11]["how"] == "click"
    assert all(rep["frames"][i]["how"] == "slide" for i in range(6, 11))
    assert abs(rep["frames"][11]["x"] - 120) <= 1


def test_click_on_a_later_frame_tracks_backward_too():
    _, _, rep = region_track(_two_hands(), [{"frame": 6, "x": 90, "y": 100}], min_area=50, smooth=1)
    assert rep["frames"][0]["how"] == "found" and abs(rep["frames"][0]["x"] - 59.5) <= 1


def test_tiny_blob_is_ignored():
    m = _two_hands(drop_a=(5,))
    m[5, 98:102, 72:76] = 1  # a 16 px speck where A was
    _, picked, rep = region_track(m, [{"frame": 0, "x": 60, "y": 100}], min_area=50, max_jump=60, smooth=1)
    assert rep["frames"][5]["how"] == "slide" and picked[5].sum() == 0


def test_nothing_at_the_click_raises():
    try:
        region_track(torch.zeros(N, H, W), [{"frame": 0, "x": 60, "y": 100}])
    except ValueError as e:
        assert "nothing detected" in str(e)
    else:
        raise AssertionError("no raise")


def test_no_click_raises():
    try:
        region_track(_two_hands(), "")
    except ValueError as e:
        assert "no click" in str(e)
    else:
        raise AssertionError("no raise")


def test_node_returns_json_report():
    sq, picked, rep = MpiRegionTrack().doit(_two_hands(), json.dumps([{"frame": 0, "x": 60, "y": 100}]), 50, 120, 5)
    assert sq.shape == (N, H, W) and picked.shape == (N, H, W) and json.loads(rep)["side"] == 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

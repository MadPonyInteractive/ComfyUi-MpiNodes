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
    sq, _, rep = region_track(_two_hands(miss=(4, 5)), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1)
    assert [rep["frames"][i]["how"] for i in (4, 5)] == ["slide"] * 2 and rep["frames"][6]["how"] == "found"
    x4, _ = _centre(sq, 4)
    assert abs(x4 - 79.5) <= 1, x4  # a third of the way from frame 3 (74.5) to frame 6 (89.5)


def test_three_missed_frames_lose_it_until_a_click():
    """DaVinci's model (Fabio 2026-12-03): lost after 3 misses in a row; the detection coming back is not tracked."""
    _, _, rep = region_track(_two_hands(miss=(4, 5, 6)), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1)
    assert rep["held"] == list(range(4, N))
    _, _, rep = region_track(_two_hands(miss=(4, 5, 6)), [{"frame": 0, "x": 60, "y": 100}, {"frame": 9, "x": 105, "y": 100}],
                             min_area=50, smooth=1)
    assert [f["how"] for f in rep["frames"][4:9]] == ["slide"] * 5
    assert rep["frames"][9]["how"] == "click" and [f["how"] for f in rep["frames"][10:]] == ["found"] * 2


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


def test_tracking_runs_forward_from_the_click_only():
    """Fabio 2026-12-03: nothing before the first click is tracked or redrawn."""
    _, _, rep = region_track(_two_hands(), [{"frame": 6, "x": 90, "y": 100}], min_area=50, smooth=1)
    assert [f["how"] for f in rep["frames"][:6]] == ["none"] * 6 and rep["held"] == []
    assert rep["frames"][6]["how"] == "click" and all(f["how"] == "found" for f in rep["frames"][7:])


EN = 30  # the exit clip: hand A (20x20) walks DOWN 10 px a frame from y=100 and leaves the frame from frame 11;
         # hand B (30x30) stands 80 px right of where A leaves (Fabio's chalkboard clip, 2026-12-03)


def _exit_clip(detect_a=True):
    g = torch.Generator().manual_seed(3)
    bg, a, b = torch.rand(H, W, generator=g), torch.rand(20, 20, generator=g), torch.rand(30, 30, generator=g)
    masks, frames = torch.zeros(EN, H, W), torch.zeros(EN, H, W, 3)
    for i in range(EN):
        f = bg.clone()
        r0 = 90 + 10 * i
        if r0 < H:
            r1 = min(r0 + 20, H)
            f[r0:r1, 140:160] = a[:r1 - r0]
            if detect_a:
                masks[i, r0:r1, 140:160] = 1
        f[150:180, 215:245] = b
        masks[i, 150:180, 215:245] = 1
        frames[i] = f[..., None].expand(H, W, 3)
    return masks, frames


def test_a_hand_that_leaves_the_frame_is_lost_not_swapped_for_the_other():
    masks, frames = _exit_clip()
    for imgs in (None, frames):
        _, picked, rep = region_track(masks, [{"frame": 0, "x": 150, "y": 100}], min_area=50, smooth=1, images=imgs)
        assert all(f["how"] == "found" for f in rep["frames"][1:11])
        assert rep["held"] == list(range(11, EN)) and picked[11:].sum() == 0


def test_pixel_follow_stops_at_the_frame_edge():
    """SAM3 never sees A: the pixels carry it down to the border and stop there - the still background by the
    border must not be followed, nor B re-found."""
    masks, frames = _exit_clip(detect_a=False)
    _, _, rep = region_track(masks, [{"frame": 0, "x": 150, "y": 100}], min_area=50, smooth=1, images=frames)
    hows = [f["how"] for f in rep["frames"]]
    assert "pixel" in hows[1:9] and "found" not in hows
    k = hows.index("held")
    assert k <= 11 and hows[k:] == ["held"] * (EN - k)


def test_tiny_blob_is_ignored():
    m = _two_hands(drop_a=(5,))
    m[5, 98:102, 72:76] = 1  # a 16 px speck where A was
    _, picked, rep = region_track(m, [{"frame": 0, "x": 60, "y": 100}], min_area=50, max_jump=60, smooth=1)
    assert rep["frames"][5]["how"] == "slide" and picked[5].sum() == 0


def test_nothing_detected_anywhere_still_tracks_with_a_default_side():
    """A face word on a hand: SAM3 sees nothing. The click holds, the square takes 1/6 of the short side, and the
    report says nothing was seen (the app tells the user); no raise (Fabio 2026-12-03)."""
    sq, _, rep = region_track(torch.zeros(N, H, W), [{"frame": 0, "x": 60, "y": 100}], smooth=1)
    assert rep["seen"] is False and rep["side"] == H // 6 and int(sq[0].sum().sqrt()) == H // 6
    assert rep["frames"][0]["how"] == "click" and rep["held"] == list(range(1, N))


def test_nothing_detected_anywhere_follows_the_pixels_from_the_click():
    _, _, rep = region_track(torch.zeros(N, H, W), [{"frame": 0, "x": 60, "y": 100}], smooth=1,
                             images=_textured_clip())
    assert rep["seen"] is False and rep["held"] == []
    assert all(f["how"] == "pixel" for f in rep["frames"][1:])
    assert abs(rep["frames"][N - 1]["x"] - (59.5 + 5 * (N - 1))) <= 2


def test_a_detection_marks_the_report_seen():
    _, _, rep = region_track(_two_hands(), [{"frame": 0, "x": 60, "y": 100}], min_area=50)
    assert rep["seen"] is True


def test_no_click_raises():
    try:
        region_track(_two_hands(), "")
    except ValueError as e:
        assert "no click" in str(e)
    else:
        raise AssertionError("no raise")


def _textured_clip(hide_from=None):
    """A still noise background and a 20x20 noise 'hand' walking right 5 px a frame from x=60 (as hand A), the
    clip as IMAGE (N, H, W, 3). hide_from: from that frame on the hand is gone (background only)."""
    g = torch.Generator().manual_seed(7)
    bg = torch.rand(H, W, generator=g)
    hand = torch.rand(20, 20, generator=g)
    frames = torch.zeros(N, H, W, 3)
    for i in range(N):
        f = bg.clone()
        if hide_from is None or i < hide_from:
            f[90:110, 50 + 5 * i:70 + 5 * i] = hand
        frames[i] = f[..., None].expand(H, W, 3)
    return frames


def _seen_until(k):
    """Hand A detected on frames 0..k-1 only (SAM3 lost it after)."""
    m = torch.zeros(N, H, W)
    for i in range(k):
        m[i, 90:110, 50 + 5 * i:70 + 5 * i] = 1
    return m


def test_without_images_a_lost_hand_holds_as_before():
    _, _, rep = region_track(_seen_until(4), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1)
    assert rep["held"] == list(range(4, N))


def test_pixel_follow_carries_on_where_detection_stops():
    _, _, rep = region_track(_seen_until(4), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1,
                             images=_textured_clip())
    assert [f["how"] for f in rep["frames"][4:]] == ["pixel"] * (N - 4) and rep["held"] == []
    for i in range(4, N):
        assert abs(rep["frames"][i]["x"] - (59.5 + 5 * i)) <= 2, (i, rep["frames"][i]["x"])


def test_a_detected_thing_is_lost_when_the_pixels_go_unconfirmed_too_long():
    """Fabio's chalkboard clip: the hand went behind a jacket and the pixels followed the jacket's edge 70 frames.
    A thing the detection saw may be followed by its pixels alone for `bridge` frames, then it is lost."""
    _, _, rep = region_track(_seen_until(4), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1,
                             images=_textured_clip(), bridge=4)
    assert [f["how"] for f in rep["frames"][4:8]] == ["pixel"] * 4 and rep["held"] == list(range(8, N))


def test_a_thing_never_detected_is_followed_past_the_bridge():
    """The anime hand: a click with no blob under it carries on by its pixels as long as they hold."""
    _, _, rep = region_track(torch.zeros(N, H, W), [{"frame": 0, "x": 60, "y": 100}], smooth=1,
                             images=_textured_clip(), bridge=2)
    assert all(f["how"] == "pixel" for f in rep["frames"][1:])


def test_pixel_follow_from_a_click_with_no_detection():
    """DaVinci's way: the thing is never detected after the click; the click alone carries it on."""
    m = _seen_until(3)
    _, _, rep = region_track(m, [{"frame": 0, "x": 60, "y": 100}, {"frame": 6, "x": 90, "y": 100}], min_area=50,
                             smooth=1, images=_textured_clip())
    assert rep["frames"][6]["how"] == "click" and all(f["how"] == "pixel" for f in rep["frames"][7:])
    assert abs(rep["frames"][N - 1]["x"] - (59.5 + 5 * (N - 1))) <= 2


def test_pixel_follow_stops_when_the_thing_is_hidden():
    _, _, rep = region_track(_seen_until(4), [{"frame": 0, "x": 60, "y": 100}], min_area=50, smooth=1,
                             images=_textured_clip(hide_from=7))
    assert [f["how"] for f in rep["frames"][4:7]] == ["pixel"] * 3
    assert rep["held"] == list(range(7, N))


def test_a_given_side_wins_and_needs_no_detection():
    sq, _, rep = region_track(torch.zeros(N, H, W), [{"frame": 0, "x": 60, "y": 100}], smooth=1,
                              images=_textured_clip(), side=30)
    assert rep["side"] == 30 and int(sq[5].sum().sqrt()) == 30
    assert all(f["how"] == "pixel" for f in rep["frames"][1:])


def test_node_returns_json_report():
    sq, picked, rep = MpiRegionTrack().doit(_two_hands(), json.dumps([{"frame": 0, "x": 60, "y": 100}]), 50, 120, 5)
    assert sq.shape == (N, H, W) and picked.shape == (N, H, W) and json.loads(rep)["side"] == 20


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

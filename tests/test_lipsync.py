"""CPU checks for lipsync.py (MpiFaceTrackCrop / MpiFaceTrackPaste) on small synthetic clips. No ComfyUI, no GPU.
Run with the engine's python:

    G:/ComfyUi/python_embeded/python.exe tests/test_lipsync.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipsync import (_LIPS_MIN_SHARE, _blobs, _dilate, gated_level_db, lab_to_rgb, match_loudness, rgb_to_lab,  # noqa: E402
                     track_crop, track_paste)

N, H, W = 9, 300, 400


def _clip(face_px=(40, 60), grow=0):
    """A textured plate with a face box that drifts right (and grows by `grow` px a frame), lips in its lower part."""
    torch.manual_seed(0)
    img = torch.rand(N, H, W, 3) * 0.5 + 0.25
    face = torch.zeros(N, H, W)
    lips = torch.zeros(N, H, W)
    for i in range(N):
        fw, fh = face_px[0] + grow * i, face_px[1] + grow * i
        x0, y0 = 40 + 3 * i, 20
        face[i, y0:y0 + fh, x0:x0 + fw] = 1
        lips[i, y0 + int(fh * 0.7):y0 + int(fh * 0.8), x0 + fw // 4:x0 + 3 * fw // 4] = 1
    return img, face, lips


def test_crop_follows_the_face_and_masks_only_the_lower_face():
    img, face, lips = _clip()
    crop, mask, info, _lf = track_crop(img, face, lips, size=128, zoom=False)
    assert crop.shape == (N, 128, 128, 3) and mask.shape == (N, 128, 128)
    assert len(set(info["sides"])) == 1  # zoom off: one side
    xs = [o[0] for o in info["origins"]]
    assert xs == sorted(xs) and xs[-1] > xs[0]  # the square moves with the face
    for i in range(N):
        rows = torch.nonzero(mask[i].any(1)).flatten()
        assert len(rows) > 0
        # the face's top (crop row of y0=20) is above the mask: the eyes are never re-made
        top_c = (20 - info["origins"][i][1]) * 128 / info["sides"][i]
        assert rows[0] > top_c + 5, (i, int(rows[0]), top_c)


def test_zoom_keeps_a_growing_face_the_same_size_in_the_crop():
    img, face, lips = _clip(face_px=(20, 30), grow=10)
    _, mask, info, _lf = track_crop(img, face, lips, size=128, zoom=True)
    assert info["sides"][-1] > info["sides"][0] * 1.5
    # the masked area, in crop pixels, stays about the same through the clip
    a0, a1 = float(mask[4].sum()), float(mask[-2].sum())  # past the 96 px side floor
    assert 0.6 < a1 / a0 < 1.6, (a0, a1)


def test_hard_cut_lowers_the_mask_top():
    img, face, lips = _clip()
    _, soft, _, _lf = track_crop(img, face, lips, size=128, zoom=False, top_cut=0.1)
    _, hard, _, _lf = track_crop(img, face, lips, size=128, zoom=False, top_cut=0.1, hard_cut=True)
    top = lambda m: int(torch.nonzero(m.any(1)).flatten()[0])
    assert top(hard[4]) > top(soft[4])


def test_mouth_objects_outside_the_face_are_ignored():
    img, face, lips = _clip()
    car = lips.clone()
    car[:, 100:110, 150:190] = 1  # a second tracked "mouth" object far from the face
    _, a, _, _lf = track_crop(img, face, lips, size=128, zoom=False)
    _, b, _, _lf = track_crop(img, face, car, size=128, zoom=False)
    assert torch.equal(a, b)


def test_a_stray_face_pixel_far_away_does_not_move_the_crop():
    img, face, lips = _clip()
    stray = face.clone()
    stray[-1, H - 5, W - 5] = 1  # one SAM3 pixel far from the face on the last frame (i2v_006, MPI-538)
    _, a, ia, _ = track_crop(img, face, lips, size=128, zoom=True)
    _, b, ib, _ = track_crop(img, stray, lips, size=128, zoom=True)
    assert ia["sides"] == ib["sides"] and ia["origins"] == ib["origins"]
    assert torch.equal(a, b)


def test_a_mouth_speck_above_the_lips_does_not_move_the_cut():
    img, face, lips = _clip()
    speck = lips.clone()
    for i in range(1, N, 2):  # SAM3 left 1-2 px specks 50-110 px above the streamer's lips on half her frames (STR1)
        speck[i, 20 + 15, 40 + 3 * i + 20] = 1
    _, a, _, la = track_crop(img, face, lips, size=128, zoom=False)
    _, b, _, lb = track_crop(img, face, speck, size=128, zoom=False)
    assert torch.equal(a, b) and torch.equal(la, lb)


def test_an_open_mouths_two_lips_both_count_and_a_speck_does_not():
    m = torch.zeros(H, W, dtype=torch.bool)
    m[100:106, 100:140] = True  # upper lip
    m[120:126, 100:140] = True  # lower lip, 14 px below: an open mouth
    m[60, 120] = True  # a speck
    kept = _blobs(m, _LIPS_MIN_SHARE)
    assert kept[100:106, 100:140].all() and kept[120:126, 100:140].all() and not kept[60, 120]


def _objects(lips, face):
    """The mouth track one object at a time, (N, k, H, W): the lips, a whole-face object, a long beard hanging below."""
    beard = torch.zeros_like(lips)
    for i in range(N):
        x0 = 40 + 3 * i
        beard[i, 20 + 45:H - 10, x0 - 5:x0 + 45] = 1  # from the cheeks down past the face box (c11)
    return torch.stack([lips, face, beard], 1)


def test_a_whole_face_or_beard_object_is_not_taken_for_lips():
    # 'mouth, lips and jaw' also tracked the whole face (moustache, c06) or the beard (c11): the cut jumped to the
    # face top and the mask covered the eyes (MPI-538, 2026-12-07)
    img, face, lips = _clip()
    _, a, _, la = track_crop(img, face, lips, size=128, zoom=False)
    _, b, _, lb = track_crop(img, face, size=128, zoom=False, mouth_objects=_objects(lips, face))
    assert torch.equal(a, b) and torch.equal(la, lb)
    _, old, _, _ = track_crop(img, face, _objects(lips, face).any(1).float(), size=128, zoom=False)
    top = lambda m: int(torch.nonzero(m.any(1)).flatten()[0])
    assert top(old[4]) < top(b[4])  # the union (today's wiring) puts the mask's top higher


def test_lips_below_the_face_box_count_with_mouth_objects():
    # SAM3 'face' stops above a beard, and the lips sit under its box (c11, c12): they must still be re-made
    img, face, lips = _clip()
    low = torch.zeros_like(lips)
    low[:, 20 + 62:20 + 68, :] = lips[:, 20 + 42:20 + 48, :]  # the lips 20 px lower: below the 60 px face box
    _, m, info, _ = track_crop(img, face, size=128, zoom=False, mouth_objects=_objects(low, face))
    s, (ox, oy) = info["sides"][4], info["origins"][4]
    big = torch.nn.functional.interpolate(m[4][None, None], size=(s, s), mode="nearest")[0, 0] > 0.5
    assert big[low[4, oy:oy + s, ox:ox + s].bool()].all()


def test_a_speck_far_off_in_the_lips_object_does_not_throw_the_lips_out():
    # H1 frame 113: no face, and the lips object carried a speck ~250 px away; its box's centre left the face, the
    # lips were thrown out and the frame kept the source mouth (MPI-538, 2026-12-11)
    img, face, lips = _clip()
    gone = face.clone()
    gone[6:] = 0
    speck = lips.clone()
    speck[7, H - 5, W - 5] = 1
    _, m, _, _ = track_crop(img, gone, size=128, zoom=False, mouth_objects=_objects(speck, face))
    assert all(float(m[i].sum()) > 0 for i in range(N))


def test_a_frame_without_lips_takes_its_neighbours_cut_and_lips():
    img, face, lips = _clip()
    gap = lips.clone()
    gap[4] = 0  # the lips object is missing on frame 4 (c11: 48/124 frames only)
    _, a, _, _ = track_crop(img, face, size=128, zoom=False, mouth_objects=_objects(lips, face))
    _, b, _, _ = track_crop(img, face, size=128, zoom=False, mouth_objects=_objects(gap, face))
    top = lambda m: int(torch.nonzero(m.any(1)).flatten()[0])
    assert abs(top(a[4]) - top(b[4])) <= 2  # without the interpolation: the cut half way down the face
    assert float((a[4] - b[4]).abs().mean()) < 0.02  # and the lips' rectangle stands in for the lips


def test_the_cut_is_smoothed_over_frames():
    img, face, lips = _clip()
    tall = lips.clone()
    tall[4, 20 + 30:20 + 42, 40 + 12 + 5:40 + 12 + 15] = 1  # frame 4 only: the lips' top 12 px higher
    _, mask, _, _lf = track_crop(img, face, tall, size=128, zoom=False)
    top = lambda m: int(torch.nonzero(m.any(1)).flatten()[0])
    assert abs(top(mask[4]) - top(mask[3])) <= 2, (top(mask[3]), top(mask[4]))  # unsmoothed: ~9 crop px


def _person(dx):
    """A second face (another person) dx px to the right of the clip's face, on every frame."""
    _, face, _ = _clip()
    other = torch.zeros_like(face)
    other[:, :, dx:] = face[:, :, :W - dx]
    return other


def test_a_face_re_found_under_a_new_id_keeps_its_mask():
    # SAM3 'face' lost H1's face on her smile and found it again as objects 1, 2, 3; the Flow kept object 0 only, so
    # the mask was empty from frame 63 to the end and the source mouth stayed (MPI-538, 2026-12-11)
    img, face, lips = _clip()
    first, again = face.clone(), face.clone()
    first[4:] = 0
    again[:4] = 0
    other = _person(250)  # another person on every frame: never taken for her
    _, a, ia, _ = track_crop(img, face, lips, size=128, zoom=False)
    _, b, ib, _ = track_crop(img, first, lips, size=128, zoom=False,
                             face_objects=torch.stack([first, other, again], 1))
    assert ia["origins"] == ib["origins"] and torch.equal(a, b)


def test_a_face_that_blinks_out_and_back_under_its_own_id_is_kept():
    # H1 object 3: frames 102-103, gone 104-105, back 106-108 under the same id
    img, face, lips = _clip()
    blink = face.clone()
    blink[4:6] = 0
    other = _person(250)
    _, m, _, _ = track_crop(img, blink, size=128, zoom=False, face_objects=torch.stack([blink, other], 1))
    assert all(float(m[i].sum()) > 0 for i in (0, 1, 2, 3, 6, 7, 8))


def test_another_persons_face_is_not_taken_when_ours_is_lost():
    img, face, lips = _clip()
    first = face.clone()
    first[4:] = 0
    lips = lips.clone()
    lips[4:] = 0  # no lips either: nothing says her face is still there
    other = _person(250)
    _, m, info, _ = track_crop(img, first, lips, size=128, zoom=False,
                               face_objects=torch.stack([first, other], 1))
    assert all(float(m[i].sum()) == 0 for i in range(4, N))
    assert max(o[0] for o in info["origins"]) < 150  # the square stays where she was


def test_a_frame_with_lips_but_no_face_takes_the_nearest_face_moved_with_the_lips():
    # H1's smiling profile, frames 109-121: no 'face' object at all, but 'mouth, lips and jaw' still found her lips
    img, face, lips = _clip()
    gone = face.clone()
    gone[6:] = 0
    _, a, ia, _ = track_crop(img, face, lips, size=128, zoom=False)
    _, b, ib, _ = track_crop(img, gone, lips, size=128, zoom=False)
    assert all(float(b[i].sum()) > 0 for i in range(N))
    assert float((a - b).abs().mean()) < 0.01, float((a - b).abs().mean())
    _, c, _, _ = track_crop(img, gone, size=128, zoom=False, mouth_objects=_objects(lips, face))
    assert all(float(c[i].sum()) > 0 for i in range(N))


def _book(i0):
    """A small, wide 'face' far below-left of the clip's face from frame i0 on (H1: a face printed on the book she
    holds up, found by SAM3 'face' once it lost her real face in a broad grin)."""
    book = torch.zeros(N, H, W)
    book[i0:, 220:240, 5:60] = 1
    return book


def test_a_far_new_face_is_not_taken_while_her_lips_are_still_where_her_face_was():
    # H1, the engine's tracks (MPI-538, 2026-12-11): face lost f108-110, a printed face on the book found f111, ~270 px
    # away; the crop slid onto the book and her last second kept the source mouth. Her lips never moved.
    img, face, lips = _clip()
    gone = face.clone()
    gone[6:] = 0
    _, a, ia, _ = track_crop(img, face, size=128, zoom=False, mouth_objects=_objects(lips, face))
    _, b, ib, _ = track_crop(img, gone, size=128, zoom=False, mouth_objects=_objects(lips, face),
                             face_objects=torch.stack([gone, _book(6)], 1))
    assert all(float(b[i].sum()) > 0 for i in range(N))  # her face, moved with her lips, on every frame
    assert all(abs(ib["origins"][i][0] - ia["origins"][i][0]) <= 3 and abs(ib["origins"][i][1] - ia["origins"][i][1]) <= 3
               for i in range(N)), (ia["origins"], ib["origins"])


def test_after_a_cut_the_new_face_is_still_taken():
    # A cut: her face AND her lips leave together, and a face appears elsewhere with its own lips: that is taken.
    img, face, lips = _clip()
    cut = face.clone()
    cut[6:] = 0
    new = torch.zeros_like(face)
    new[6:, 200:260, 250:290] = 1
    lips2 = lips.clone()
    lips2[6:] = 0
    lips2[6:, 242:248, 260:280] = 1
    _, m, info, _ = track_crop(img, cut, size=128, zoom=False, mouth_objects=_objects(lips2, cut),
                               face_objects=torch.stack([cut, new], 1))
    assert float(m[N - 1].sum()) > 0 and info["origins"][N - 1][0] > 150  # the square moved to the new face
    # (frames next to the cut are in between: the 7-frame box smoothing slides across a cut, as before)


def test_lips_far_from_the_face_do_not_bring_it_back():
    img, face, lips = _clip()
    gone = face.clone()
    gone[6:] = 0
    far = lips.clone()
    far[6:] = 0
    far[6:, 200:206, 300:330] = 1  # someone else's mouth, far from where her face was
    _, m, _, _ = track_crop(img, gone, far, size=128, zoom=False)
    assert all(float(m[i].sum()) == 0 for i in range(6, N))


def _profile(k=1):
    """A near-profile face at scale k: a wide face box, the lips at its front (right), the ear at its back (left)
    level with the nose and mouth, i.e. under the mask's cut. Returns face, lips, ear (N, H*k, W*k)."""
    face = torch.zeros(N, H * k, W * k)
    lips, ear = torch.zeros_like(face), torch.zeros_like(face)
    for i in range(N):
        x0, y0 = (60 + 2 * i) * k, 40 * k
        face[i, y0:y0 + 80 * k, x0:x0 + 90 * k] = 1
        lips[i, y0 + 56 * k:y0 + 64 * k, x0 + 70 * k:x0 + 88 * k] = 1
        ear[i, y0 + 36 * k:y0 + 60 * k, x0 + 8 * k:x0 + 22 * k] = 1
    return face, lips, ear


def _at(mask, info, i, x, y, size=128):
    """The crop mask's value at frame i's clip pixel (x, y)."""
    (ox, oy), s = info["origins"][i], info["sides"][i]
    return float(mask[i, int((y - oy) * size / s), int((x - ox) * size / s)])


def test_the_ear_of_a_profile_face_is_taken_out_of_the_mask():
    # ACP tests flowLipSync_002 (MPI-1975): an old man in near profile, his ear re-made and moving on every frame
    img, _, _ = _clip()
    face, lips, ear = _profile()
    _, a, info, _ = track_crop(img, face, size=128, zoom=False, mouth_objects=lips[:, None] > 0.5)
    _, b, info_b, _ = track_crop(img, face, size=128, zoom=False, mouth_objects=lips[:, None] > 0.5,
                                 ear_objects=ear[:, None] > 0.5)
    assert info == info_b
    for i in range(N):
        x0 = 60 + 2 * i
        assert _at(a, info, i, x0 + 15, 40 + 48) == 1.0  # today: the ear is in the mask
        assert _at(b, info, i, x0 + 15, 40 + 48) == 0.0  # the ear's centre is the source's
        assert _at(b, info, i, x0 + 5, 40 + 48) == 0.0  # and its grown edge, so the feather stays off it
        assert _at(b, info, i, x0 + 79, 40 + 60) == 1.0  # the lips are still re-made
        assert _at(b, info, i, x0 + 50, 40 + 70) == 1.0  # and the jaw between them
    assert float(b.sum()) < float(a.sum())


def test_an_ear_object_on_the_lips_or_the_whole_head_is_not_taken():
    img, _, _ = _clip()
    face, lips, _ = _profile()
    mouth = lips[:, None] > 0.5
    _, a, _, _ = track_crop(img, face, size=128, zoom=False, mouth_objects=mouth)
    head = face.clone()
    head[:, 30:130, 50:170] = 1  # the whole head taken for an ear
    on_lips = torch.zeros_like(lips)
    on_lips[:, 90:110, 120:160] = 1  # a jaw/mouth blob over the lips taken for an ear
    _, b, _, _ = track_crop(img, face, size=128, zoom=False, mouth_objects=mouth,
                            ear_objects=torch.stack([head, on_lips], 1) > 0.5)
    assert torch.equal(a, b)


def test_the_ear_is_cut_on_a_smaller_copy_too():
    # Lip Sync finds the face on a copy no wider than 1920 and cuts the squares from the file (MPI-538, MPI-1829)
    face2, lips2, ear2 = _profile(2)
    img2 = torch.rand(N, H * 2, W * 2, 3)
    face, lips, ear = _profile()
    _, b, info, _ = track_crop(None, face, size=128, zoom=False, mouth_objects=lips[:, None] > 0.5,
                               ear_objects=ear[:, None] > 0.5, frames=(img2[i:i + 4] for i in range(0, N, 4)),
                               src_size=(W * 2, H * 2))
    for i in range(N):
        x0 = (60 + 2 * i) * 2
        assert _at(b, info, i, x0 + 30, 80 + 96) == 0.0  # the ear, in the file's pixels
        assert _at(b, info, i, x0 + 158, 80 + 120) == 1.0  # the lips


def test_no_face_raises():
    img, face, lips = _clip()
    try:
        track_crop(img, face * 0, lips, size=128)
    except ValueError as e:
        assert "no face" in str(e)
    else:
        raise AssertionError("an empty face mask must fail loudly")


def test_lab_round_trip():
    x = torch.rand(1000, 3)
    assert (lab_to_rgb(rgb_to_lab(x)) - x).abs().max() < 1e-3


def test_paste_keeps_outside_and_grades_the_inside_back():
    img, face, lips = _clip()
    crop, mask, info, _lf = track_crop(img, face, lips, size=128, zoom=False)
    dark = (crop * 0.85).clamp(0, 1)  # what a video model hands back: the same face, darker
    out = track_paste(img, dark, mask, info, color_match=True)
    raw = track_paste(img, dark, mask, info, color_match=False)
    # outside the face's square nothing changes
    assert torch.equal(out[:, :, :20], img[:, :, :20])
    # inside the mask the matched paste sits with the source, the raw one is darker
    i = 4
    x, y, s = info["origins"][i][0], info["origins"][i][1], info["sides"][i]
    m = torch.nn.functional.interpolate(mask[i][None, None], size=(s, s))[0, 0] > 0.5
    src_l = rgb_to_lab(img[i, y:y + s, x:x + s])[m][:, 0].mean()
    assert abs(float(rgb_to_lab(out[i, y:y + s, x:x + s])[m][:, 0].mean() - src_l)) < 1.0
    assert float(src_l - rgb_to_lab(raw[i, y:y + s, x:x + s])[m][:, 0].mean()) > 3.0


def test_keep_light_keeps_the_sources_light_and_the_renders_detail():
    # A face lit blue from the left (a smooth ramp: the light) and a neutral re-render carrying fine detail
    # (an 8 px checker): the paste must keep the ramp, per pixel, and add only the checker (MPI-557).
    n, size, s, x0 = 3, 200, 128, 36
    xs = torch.linspace(0, 1, size)
    img = torch.full((n, size, size, 3), 0.3)
    img[..., 2] = 0.3 + 0.4 * (1 - xs)  # blue falls off left to right
    yy, xx = torch.meshgrid(torch.arange(s), torch.arange(s), indexing="ij")
    detail = (((yy // 4) + (xx // 4)) % 2).float() * 0.1 - 0.05
    gen = (0.5 + detail)[None, ..., None].expand(n, s, s, 3).clone()
    mask = torch.zeros(n, s, s)
    mask[:, 32:96, 32:96] = 1
    info = {"sides": [s] * n, "origins": [(x0, x0)] * n}
    out = track_paste(img, gen, mask, info, keep_light=True)
    graded = track_paste(img, gen, mask, info, color_match=True)
    a, b = x0 + 40, x0 + 88  # the mask's inside, clear of the feathered edge
    want = img[:, a:b, a:b] + detail[40:88, 40:88][None, ..., None]
    assert (out[:, a:b, a:b] - want).abs().max() < 0.01  # the source's light + only the render's detail
    assert torch.equal(out[:, :, :x0], img[:, :, :x0])  # outside the square untouched
    # the blue ramp across the face survives keep_light; the one grade flattens it
    ramp = float(img[0, 64, a, 2] - img[0, 64, b - 1, 2])
    assert abs(float(out[0, 64, a, 2] - out[0, 64, b - 1, 2]) - ramp) < 0.11  # 0.1 = the checker's swing
    assert abs(float(graded[:, a:b, a:b, 2].mean(1)[:, :8].mean() - graded[:, a:b, a:b, 2].mean(1)[:, -8:].mean())) < 0.02


def _textured(s, seed=1):
    torch.manual_seed(seed)
    t = torch.nn.functional.interpolate(torch.rand(1, 3, s // 4, s // 4), size=(s, s), mode="bicubic", align_corners=False)
    return t[0].movedim(0, -1).clamp(0, 1)


def test_lock_puts_a_drifted_render_back_on_the_source():
    # The render is the source's face moved 1.5 px right, 1 px up and zoomed 2%: the lock finds that and undoes it.
    from lipsync import _lock, _warp
    s = 160
    src = _textured(s)
    mask = torch.zeros(s, s, dtype=torch.bool)
    mask[30:130, 35:125] = True
    c = (79.5, 79.5)
    ren = _warp(src, 1.02, (-1.0, 1.5), c)
    sc, d, cc = _lock(src, ren, mask)
    back = _warp(ren, sc, d, cc)
    inner = slice(45, 115)
    assert (back[inner, inner] - src[inner, inner]).abs().mean() < 0.25 * (ren[inner, inner] - src[inner, inner]).abs().mean()
    assert abs(sc - 1 / 1.02) < 0.011


def test_lock_leaves_a_different_face_alone():
    from lipsync import _lock
    s = 160
    mask = torch.zeros(s, s, dtype=torch.bool)
    mask[30:130, 35:125] = True
    assert _lock(_textured(s, 1), _textured(s, 2), mask) is None


def test_paste_lock_and_feather_are_off_by_default():
    img, face, lips = _clip()
    crop, mask, info, _lf = track_crop(img, face, lips, size=128, zoom=False)
    gen = (crop * 0.9).clamp(0, 1)
    assert torch.equal(track_paste(img, gen, mask, info), track_paste(img, gen, mask, info, lock=False, feather_div=80))
    wide = track_paste(img, gen, mask, info, color_match=False, feather_div=16)
    assert not torch.equal(wide, track_paste(img, gen, mask, info, color_match=False))


def test_paste_keeps_the_shortest_count():
    img, face, lips = _clip()
    crop, mask, info, _lf = track_crop(img, face, lips, size=128, zoom=False)
    assert track_paste(img, crop[:7], mask, info).shape[0] == 7

def test_lips_free_is_zero_over_the_grown_lips_only():
    img, face, lips = _clip(face_px=(80, 120))
    _, mask, info, free = track_crop(img, face, lips, size=128, zoom=False)
    assert free.shape == (N, 128, 128)
    for i in range(N):
        s, (x, y) = info["sides"][i], info["origins"][i]
        k = 128 / s
        ly, lx = torch.nonzero(lips[i]).float().mean(0)  # the lips' centre in source px
        cy, cx = int((ly - y) * k), int((lx - x) * k)
        assert free[i, cy, cx] == 0  # the lips are free
        assert free[i, :5].min() == 1  # the top of the crop (eyes, hair) is held
        assert 0 < (free[i] == 0).float().mean() < 0.9
    # grown by 40 px at 512 = 10 px at 128: the zero area reaches past the lips' own box
    lb = torch.nonzero(lips[0])
    top_c = int((lb[:, 0].min() - info["origins"][0][1]) * 128 / info["sides"][0])
    rows = torch.nonzero((free[0] == 0).any(1)).flatten()
    assert rows[0] <= top_c - 8, (int(rows[0]), top_c)


def test_dilate_and_blobs_give_max_pools_values_far_faster():
    # _dilate's and _blobs' 3x3 passes are shifted maxima now: the same values as F.max_pool2d (padding = outside
    # ignored), ~100x faster on the CPU. The pool was 12 of a 2912x1680 Lip Sync run's 20 minutes (MPI-538).
    import time
    F = torch.nn.functional

    def pool_dilate(m, r):  # the old _dilate, verbatim
        x = m[None, None] if m.dim() == 2 else m[:, None]
        for k in range(int(r)):
            if k % 2 == 0:
                x = F.max_pool2d(x, 3, 1, 1)
            else:
                x = torch.maximum(F.max_pool2d(x, (1, 3), 1, (0, 1)), F.max_pool2d(x, (3, 1), 1, (1, 0)))
        return x[0, 0] if m.dim() == 2 else x[:, 0]

    g = torch.Generator().manual_seed(5)
    for shape, r in (((37, 53), 0), ((37, 53), 1), ((37, 53), 2), ((64, 48), 9), ((3, 40, 31), 6), ((1, 5), 4)):
        m = (torch.rand(shape, generator=g) > 0.97).float()
        m[..., 0, 0] = 1  # a pixel on the corner: the border is where padding differs
        assert torch.equal(_dilate(m, r), pool_dilate(m, r)), (shape, r)
    soft = torch.rand(20, 30, generator=g)
    assert torch.equal(_dilate(soft, 5), pool_dilate(soft, 5))  # any values, not only 0/1
    blob = torch.zeros(120, 160, dtype=torch.bool)
    blob[10:50, 10:60] = True
    blob[70:80, 100:150] = True
    blob[90, 20] = True
    assert torch.equal(_blobs(blob), blob & (torch.arange(120)[:, None] < 60))  # the big one only
    big = (torch.rand(1000, 1000, generator=g) > 0.999).float()
    t = time.time(); fast = _dilate(big, 20); t_fast = time.time() - t
    t = time.time(); slow = pool_dilate(big, 20); t_slow = time.time() - t
    assert torch.equal(fast, slow) and t_fast < t_slow / 5, (t_fast, t_slow)


def test_lips_free_without_a_mouth_mask_holds_everything():
    img, face, _ = _clip()
    *_, free = track_crop(img, face, None, size=128, zoom=False)
    assert free.min() == 1


def _speech(rate, seconds, db, pauses=True):
    """A 220 Hz tone at `db` dBFS RMS, with every other half second silent (a talker's pauses) when `pauses`."""
    t = torch.arange(int(rate * seconds)) / rate
    w = torch.sin(2 * torch.pi * 220 * t) * (2 ** 0.5) * 10 ** (db / 20)
    if pauses:
        w = w * ((t * 2).floor() % 2 == 0)
    return {"waveform": w.reshape(1, 1, -1).repeat(1, 2, 1), "sample_rate": rate}


def test_level_gates_out_the_pauses():
    # Half the clip silent: the plain mean power sits 3 dB under the talking (-23); the gate drops the silent
    # blocks, so only blocks straddling a pause edge still pull it down (BS.1770 meters do the same).
    a, b = _speech(44100, 4, -20, pauses=True), _speech(44100, 4, -20, pauses=False)
    assert abs(gated_level_db(b["waveform"], 44100) + 20) < 0.1
    assert -22.5 < gated_level_db(a["waveform"], 44100) < -20


def test_match_loudness_turns_a_loud_voice_down_to_the_source():
    # LipDub's L4 case: the voice ~11 dB over the clip's own sound (MPI-538 T89L).
    ref = _speech(48000, 3, -20)
    out, report = match_loudness(_speech(44100, 3, -9), ref)
    assert abs(gated_level_db(out["waveform"], 44100) - gated_level_db(ref["waveform"], 48000)) < 0.1, report
    assert out["sample_rate"] == 44100


def test_match_loudness_holds_the_peak():
    out, report = match_loudness(_speech(44100, 3, -30), _speech(44100, 3, -3), max_gain_db=60)
    assert float(out["waveform"].abs().max()) <= 10 ** (-1 / 20) + 1e-6, report


def test_match_loudness_falls_back_then_leaves_alone():
    silent = {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 44100}
    fb = _speech(44100, 3, -18)
    out, _ = match_loudness(_speech(44100, 3, -9), silent, fb)
    assert abs(gated_level_db(out["waveform"], 44100) - gated_level_db(fb["waveform"], 44100)) < 0.1
    out, report = match_loudness(_speech(44100, 3, -9), silent, None)
    assert abs(gated_level_db(out["waveform"], 44100) + 23) < 0.1, report
    voice = {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 44100}
    out, report = match_loudness(voice, fb)
    assert out is voice and report.startswith("unchanged")


def _room_noise(rate, seconds, db):
    """Steady noise at `db` dBFS RMS, no pauses: a silent clip's room tone, which passes the BS.1770 gate."""
    g = torch.Generator().manual_seed(0)
    w = torch.randn(int(rate * seconds), generator=g) * 10 ** (db / 20)
    return {"waveform": w.reshape(1, 1, -1).repeat(1, 2, 1), "sample_rate": rate}


def test_room_noise_is_no_speech():
    # Grantiz videoTrim_005 (MPI-538): nobody speaks, the room measures -45 dB, and the voice was levelled down to it.
    room = _room_noise(48000, 3, -45)
    out, report = match_loudness(_speech(44100, 3, -9), room)
    assert abs(gated_level_db(out["waveform"], 44100) + 23) < 0.1, report
    fb = _speech(44100, 3, -24)
    out, report = match_loudness(_speech(44100, 3, -9), room, fb)
    assert abs(gated_level_db(out["waveform"], 44100) - gated_level_db(fb["waveform"], 44100)) < 0.1, report
    assert "reference_fallback" in report


def test_quiet_real_speech_is_still_matched():
    # The quietest talking clip measured -27.6 dB (L5): over the -35 floor, so it is matched, not replaced.
    ref = _speech(48000, 3, -30)
    out, report = match_loudness(_speech(44100, 3, -9), ref)
    assert abs(gated_level_db(out["waveform"], 44100) - gated_level_db(ref["waveform"], 48000)) < 0.1, report
    assert "(reference)" in report


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

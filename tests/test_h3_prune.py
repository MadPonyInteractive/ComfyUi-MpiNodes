"""CPU checks for h3_prune's reference keep masks (Cubric Studio MPI-1727). No ComfyUI, no weights:

    G:/ComfyUi/python_embeded/python.exe -I tests/test_h3_prune.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h3_prune as hp  # noqa: E402


def textured(h, w, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand((h, w, 3), generator=g)


def test_frame_groups():
    for n in range(1, 8):
        frames = 17 * n + 5
        groups = hp.frame_groups(frames)
        assert len(groups) == 5 * n + 2, (frames, len(groups))
        assert groups[:6] == [0, 1, 5, 9, 13, 17]


def smooth(h, w, seed=0):
    """Low-frequency texture, as real frames are: a coarse-to-fine motion search cannot follow white noise."""
    g = torch.Generator().manual_seed(seed)
    small = torch.rand((1, 3, max(2, h // 8), max(2, w // 8)), generator=g)
    return torch.nn.functional.interpolate(small, size=(h, w), mode="bicubic")[0].permute(1, 2, 0).clamp(0, 1)


def test_flat_picture_drops_all_but_one():
    keep = hp.picture_keep(torch.full((384, 640, 3), 0.5))
    assert keep.shape == (1, 12, 20)
    assert keep.sum() == 1


def test_gradient_picture_is_predicted():
    ramp = torch.linspace(0, 1, 640)[None, :, None].expand(384, 640, 3)
    assert hp.picture_keep(ramp).float().mean() < 0.05


def test_texture_kept_background_dropped():
    img = torch.full((384, 640, 3), 0.5)
    img[96:288, 192:448] = textured(192, 256)
    keep = hp.picture_keep(img)[0]
    assert keep[3:9, 6:14].all(), "the textured patch must stay"
    assert not keep[:2].any() and not keep[-2:].any(), "the flat border must go"


def test_odd_size_pads_to_whole_tokens():
    assert hp.picture_keep(textured(100, 70)).shape == (1, 4, 3)


def test_uint8_and_float_agree():
    img = textured(256, 256, 3)
    u8 = (img * 255).round().to(torch.uint8)
    assert torch.equal(hp.picture_keep(img), hp.picture_keep(u8))


def test_still_video_keeps_only_the_first_frame():
    frame = torch.full((192, 256, 3), 0.5)
    frame[64:128, 64:192] = textured(64, 128)
    video = frame[None].repeat(22, 1, 1, 1)  # 17 + 5 frames -> 7 token frames
    keep = hp.video_keep(video)
    assert keep.shape == (7, 6, 8)
    assert keep[0].any(), "the intra frame carries the detail"
    assert not keep[1:5].any(), "repeats of frame 0 cost nothing"
    assert keep.float().mean() <= 0.3 + 1e-6


def test_moving_patch_is_kept():
    patch = smooth(32, 32, 5)
    frames = []
    for t in range(22):
        f = torch.full((192, 256, 3), 0.5)
        x = 16 + 6 * t
        f[80:112, x:x + 32] = patch
        frames.append(f)
    keep = hp.video_keep(torch.stack(frames))
    assert keep[2:6].any(dim=(1, 2)).all(), "each token frame keeps the moving patch"
    assert not keep[2:6, 0].any(), "the static top row goes"


def test_priority_drop_share():
    keep = hp.video_keep(torch.rand((39, 128, 128, 3)))  # 17 * 2 + 5 -> 12 token frames, all noisy
    assert keep.shape == (12, 4, 4)
    assert abs(keep.float().mean().item() - 0.3) < 0.01


def test_motion_search_finds_a_shift():
    ref = hp.to_luma(smooth(128, 128, 9))
    cur = hp._shift(ref, 3, -5)  # cur[y, x] = ref[y + 3, x - 5]
    vec, pred = hp.motion_search(cur, ref, 16)
    inner = vec[:, 1:-1, 1:-1]
    assert (inner[..., 0] == 3).all() and (inner[..., 1] == -5).all()
    assert torch.equal(pred[:, 16:-16, 16:-16], cur[:, 16:-16, 16:-16])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} passed")

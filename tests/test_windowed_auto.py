"""CPU check for MpiWindowedSampler's automatic window (window_frames = 0). No ComfyUI, no GPU. Run with the engine's python:

    G:/ComfyUi/python_embeded/python.exe tests/test_windowed_auto.py

The ceiling must land inside what MiniMax H3 refines were MEASURED to do (Cubric Studio
MPI-1350, RTX 4060 Ti 16 GB, and the same card held down to 12 GB): never above the
largest pass that still ran at full speed, and not needlessly far below it.
"""
import os
import sys
import types

import torch  # noqa: F401 -- before the pack root goes on the path: its json.py shadows the stdlib torch imports
import tqdm.auto  # noqa: F401 -- same

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

for name in ("comfy", "comfy.model_management", "comfy.sample", "comfy.utils", "comfy.nested_tensor",
             "latent_preview", "folder_paths"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["comfy.nested_tensor"].NestedTensor = object
sys.modules["comfy"].samplers = sys.modules.setdefault("comfy.samplers", types.ModuleType("comfy.samplers"))
sys.modules["comfy.samplers"].KSAMPLER = object  # sampler.py subclasses it at import
sys.modules["latent_preview"].prepare_callback = None
mm = sys.modules["comfy.model_management"]
sys.modules["comfy"].model_management = mm

import sampler  # noqa: E402

sampler._card_free = lambda dev: None  # never ask a real card here; tests that need it set their own
GIB = sampler.GIB
P2K = 1152 * 2048  # 2.36 M px
P1M = 768 * 1344   # 1.03 M px

# (output px, usable GiB auto saw, largest full-speed pass, smallest pass that failed or crawled)
MEASURED = [
    (P2K, 10.5, 124, 141),   # 12 GB: 141 streamed weights over PCIe, 3x slower a frame
    (P2K, 10.0, 124, 141),   # the same card on a busier desktop
    (P2K, 14.6, 192, 209),   # 16 GB: 209 ran out of memory
    (P1M, 14.7, 447, None),  # 16 GB: never failed up to 447
]


def test_never_above_what_ran_at_full_speed():
    for area, usable, ok, bad in MEASURED:
        got = sampler.auto_window_frames(area, usable * GIB)
        assert got <= ok, (area, usable, got, ok)
        if bad:
            assert got < bad, (area, usable, got, bad)
        assert type(got) is int, type(got)


def test_h3_windows_only_for_memory():
    # MPI-1866: no speed cap. A card that holds the clip refines it in ONE pass.
    # 16 GB at 2K holds ~172 (192 ran there), no longer stopped at ~105.
    assert 165 <= sampler.auto_window_frames(P2K, 14.6 * GIB) <= 192
    # 12 GB at 2K: memory still binds (107 ran at full speed, 141 crawled).
    assert 100 <= sampler.auto_window_frames(P2K, 10.5 * GIB) < 141
    # 4K portrait (2160x3840) on a 96 GB Pod with ~90 GiB usable: a 7 s clip (169
    # frames) and a 10 s one (241) are one pass. The old cap gave 51 = 9 windows.
    assert sampler.auto_window_frames(2160 * 3840, 90 * GIB) >= 241
    # 2K portrait (1472x2560) on the same Pod: a 10 s clip is one pass (old cap: 66).
    assert sampler.auto_window_frames(1472 * 2560, 90 * GIB) >= 241
    # 4K on 16 GB keeps windows: the card holds ~48.
    assert 45 <= sampler.auto_window_frames(3840 * 2176, 14.6 * GIB) <= 51
    # The overlap no longer moves an H3 ceiling.
    assert (sampler.auto_window_frames(3840 * 2176, 48 * GIB, overlap_frames=25)
            == sampler.auto_window_frames(3840 * 2176, 48 * GIB))


def test_monotonic_and_floor():
    for area in (1, 640 * 360, P1M, P2K, 2560 * 1440, 3840 * 2176, 50_000_000):
        prev = 0
        for tenth in range(0, 961):
            got = sampler.auto_window_frames(area, tenth / 10 * GIB)
            assert got >= prev, (area, tenth, got, prev)
            prev = got
        for usable in (2, 8, 16, 48):  # a bigger picture never gets a longer window
            assert sampler.auto_window_frames(area, usable * GIB) <= sampler.auto_window_frames(
                max(1, area // 2), usable * GIB)
    assert sampler.auto_window_frames(P2K, 0) == 1
    assert sampler.auto_window_frames(1, 0) == 1


class _Weights:
    def __init__(self, size):
        self.model_loaded_weight_memory = size


class _Patcher:
    def __init__(self, size):
        self.model = _Weights(size)


class _Loaded:
    def __init__(self, device, size):
        self.device, self.model = device, _Patcher(size)


def test_usable_vram_counts_evictable_models_on_the_same_device():
    mm.get_free_memory = lambda dev: 3 * GIB
    mm.current_loaded_models = [_Loaded("cuda:0", 9 * GIB), _Loaded("cuda:0", 2 * GIB),
                                _Loaded("cuda:1", 40 * GIB)]
    sys.modules["comfy"].memory_management = types.SimpleNamespace(aimdo_enabled=False)
    usable, detail = sampler.usable_vram("cuda:0")
    assert usable == 14 * GIB, usable
    assert "14.0 GiB usable" in detail and "0.0 dynamic VRAM" in detail, detail


def test_usable_vram_counts_dynamic_vram_pages_whole():
    # MPI-1866: with dynamic VRAM on, weight pages live in comfy-aimdo, which drops
    # them under pressure; the old count read 10.3 GiB on a 96 GB card.
    mm.get_free_memory = lambda dev: 10 * GIB
    mm.current_loaded_models = [_Loaded("cuda:0", 1 * GIB)]
    sys.modules["comfy"].memory_management = types.SimpleNamespace(aimdo_enabled=True)
    control = types.ModuleType("comfy_aimdo.control")
    control.get_total_vram_usage = lambda: 70 * GIB
    sys.modules["comfy_aimdo"] = types.ModuleType("comfy_aimdo")
    sys.modules["comfy_aimdo"].control = control
    sys.modules["comfy_aimdo.control"] = control
    usable, detail = sampler.usable_vram("cuda:0")
    assert usable == 81 * GIB, usable
    assert "70.0 dynamic VRAM" in detail, detail
    sys.modules["comfy"].memory_management = types.SimpleNamespace(aimdo_enabled=False)


def test_usable_vram_sees_what_other_programs_hold():
    # MPI-1991: 4 GiB held by another process left torch's free reading at 12.3 GiB on a 16 GB card while the
    # card had ~8.3 left, so windows were sized for an empty card and the run paged. The card's count wins when lower.
    mm.get_free_memory = lambda dev: 12 * GIB
    mm.current_loaded_models = [_Loaded("cuda:0", 2 * GIB)]
    sys.modules["comfy"].memory_management = types.SimpleNamespace(aimdo_enabled=False)
    try:
        sampler._card_free = lambda dev: 8 * GIB
        usable, detail = sampler.usable_vram("cuda:0")
        assert usable == 10 * GIB, usable
        assert "8.0 free on the card" in detail and "reads 12.0" in detail, detail
        sampler._card_free = lambda dev: 14 * GIB  # the card has more than torch sees: torch's reading stands
        assert sampler.usable_vram("cuda:0")[0] == 14 * GIB
        sampler._card_free = lambda dev: None  # no NVML on this engine: torch's reading, as before
        usable, detail = sampler.usable_vram("cuda:0")
        assert usable == 14 * GIB and "12.0 free +" in detail, detail
    finally:
        sampler._card_free = lambda dev: None


# LTX 2.5 stage-2 refines (Cubric Studio MPI-1450), 16 GB card, 13.7 GiB usable:
# 804 M px-frames ran at full speed, 1005 M ran out of memory.
LTX_2K = 1920 * 1088
LTX_SD = 1216 * 704


def test_ltxv_never_above_what_ran_and_stops_at_its_fastest_size():
    for area in (LTX_2K, LTX_SD):
        got = sampler.auto_window_frames(area, 13.7 * GIB, ltxv=True)
        assert got * area <= 804e6, (area, got)
        assert type(got) is int, type(got)
    # 200 M px-frames: 95 frames at 2K, 233 at 1216x704, on any card that holds it.
    for usable in (10.5, 13.7, 22, 80):
        assert 90 <= sampler.auto_window_frames(LTX_2K, usable * GIB, ltxv=True) <= 96
        assert 225 <= sampler.auto_window_frames(LTX_SD, usable * GIB, ltxv=True) <= 234
    # H3's numbers are untouched by the LTX branch (no speed cap, MPI-1866).
    assert 165 <= sampler.auto_window_frames(P2K, 14.6 * GIB) <= 192


def test_ltxv_memory_binds_only_on_small_cards():
    # ~6 GiB usable is where 200 M stops fitting at 2K.
    assert sampler.auto_window_frames(LTX_2K, 5 * GIB, ltxv=True) < 90
    prev = 0
    for tenth in range(0, 961):
        got = sampler.auto_window_frames(LTX_2K, tenth / 10 * GIB, ltxv=True)
        assert got >= prev, (tenth, got, prev)
        prev = got


class _SparsePatch:
    """Stand-in for core's SparseAttnPatch: what `_sparse_patches` recognises."""
    def __init__(self):
        self.min_tokens = 4096

    def dense_reason(self, *_):
        return None

    def reset(self):
        pass


def _sparse_guider(patch):
    mp = types.SimpleNamespace(
        callbacks={"on_cleanup": {"block_sparse_attention": [lambda model_patcher: patch.reset()],
                                  "other": [lambda model_patcher: None]}},
        load_device="cuda:0")
    return types.SimpleNamespace(model_patcher=mp)


def test_sparse_workspace_fits_what_ran_not_what_failed():
    # MPI-1866, RTX PRO 6000 96 GB (94.2 GiB usable): 2K 328 frames in one pass ran;
    # the 4K window of 205 frames asked 51.48 GiB and was refused.
    assert sampler.sparse_attention_fits(328 * 1472 * 2560, 94.2 * GIB)
    assert not sampler.sparse_attention_fits(205 * 2176 * 3840, 94.2 * GIB)
    # RTX 5090 (30.7 GiB usable): the 5 s 2K pass (124 frames) ran clean.
    assert sampler.sparse_attention_fits(124 * 1472 * 2560, 30.7 * GIB)
    # The workspace rate matches the measured block: 205 4K frames -> ~51.5 GiB.
    assert abs(205 * 2176 * 3840 * sampler.SPARSE_BYTES_PER_PX_FRAME / GIB - 51.5) < 0.6


def test_windows_run_sparse_attention_dense_and_restore_it():
    patch = _SparsePatch()
    g = _sparse_guider(patch)
    assert sampler._sparse_patches([g, g]) == [patch]
    assert sampler._sparse_patches([types.SimpleNamespace(model_patcher=types.SimpleNamespace())]) == []
    dense, why = sampler._sparse_decision([g], True, 0, None)
    assert dense == [patch] and "windows" in why
    with sampler._dense_attention(dense):
        assert patch.min_tokens == float("inf")
    assert patch.min_tokens == 4096
    try:
        with sampler._dense_attention(dense):
            raise RuntimeError("oom")
    except RuntimeError:
        pass
    assert patch.min_tokens == 4096


def test_one_pass_keeps_sparse_attention_only_when_its_workspace_fits():
    patch = _SparsePatch()
    g = _sparse_guider(patch)
    assert sampler._sparse_decision([g], False, 124 * 1472 * 2560, 30.7 * GIB) == ([], None)
    dense, why = sampler._sparse_decision([g], False, 328 * 1472 * 2560, 30.7 * GIB)
    assert dense == [patch] and "workspace" in why, why
    # No usable given: read it from the card.
    mm.get_free_memory = lambda dev: 30 * GIB
    mm.current_loaded_models = []
    sys.modules["comfy"].memory_management = types.SimpleNamespace(aimdo_enabled=False)
    assert sampler._sparse_decision([g], False, 124 * 1472 * 2560, None) == ([], None)
    # A model with no sparse attention is never touched.
    plain = types.SimpleNamespace(model_patcher=types.SimpleNamespace(callbacks={}))
    assert sampler._sparse_decision([plain], True, 10 ** 12, 1) == ([], None)


def test_h3_references_leave_room_in_the_budget():
    # Video Edit 960 (MPI-1986): a 260-frame 960x1664 refine on 16 GB (14.8 GiB usable) carrying its source clip
    # as a reference planned ONE pass on its own px-frames and ran out of memory. The reference rides in every
    # pass, so it comes off the budget first.
    P960 = 960 * 1664
    alone = sampler.auto_window_frames(P960, 14.8 * GIB)
    assert alone >= 259, alone  # the 2026-12-16 run planned a 260-frame ceiling
    ref = torch.zeros(1, 192, 37, 52, 30)  # 124 source frames, 37 latents at the output size / 32
    guider = types.SimpleNamespace(original_conds={"positive": [{"minimax_refs": [{"latent": ref}, {"tag": "image"}]}],
                                                   "negative": [{"minimax_refs": [{"latent": ref}]}]})
    refs = sampler.h3_ref_px_frames(guider, 124 / 37, 32)
    assert abs(refs - 37 * 52 * 30 * (124 / 37) * 1024) < 2, refs  # one cond counted, not both
    held = sampler.auto_window_frames(P960, 14.8 * GIB, ref_px_frames=refs)
    assert held < 260 and held < alone - 100, (held, alone)
    assert sampler.auto_window_frames(P960, 14.8 * GIB, ref_px_frames=10 ** 12) == 1  # nothing left: the floor
    assert sampler.h3_ref_px_frames(types.SimpleNamespace(original_conds={"positive": [{}]}), 3.4, 32) == 0


if __name__ == "__main__":
    test_sparse_workspace_fits_what_ran_not_what_failed()
    test_windows_run_sparse_attention_dense_and_restore_it()
    test_one_pass_keeps_sparse_attention_only_when_its_workspace_fits()
    test_never_above_what_ran_at_full_speed()
    test_h3_windows_only_for_memory()
    test_monotonic_and_floor()
    test_ltxv_never_above_what_ran_and_stops_at_its_fastest_size()
    test_ltxv_memory_binds_only_on_small_cards()
    test_usable_vram_counts_evictable_models_on_the_same_device()
    test_usable_vram_counts_dynamic_vram_pages_whole()
    test_usable_vram_sees_what_other_programs_hold()
    test_h3_references_leave_room_in_the_budget()
    print("ok")

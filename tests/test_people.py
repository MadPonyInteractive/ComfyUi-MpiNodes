"""CPU check: people.py (Cubric Studio MPI-2067), one person changed and the others laid back from the source.

- who is named: the words' track picks its person; no match = nobody is clear; one person needs no words;
- the words' track is only asked for with two people or more, the film and its track only when somebody stays;
- laid back: the kept person is the source's, the new character the film's, also where the two overlap;
- a source of another shape is cropped to the film's (centre); a source shorter than the film leaves the rest as it is;
- the file: every frame, the film's size, sound; with nobody to keep the parent's decode runs instead.

    G:/ComfyUi/python_embeded/python.exe -s tests/test_people.py

Needs ComfyUI (folder_paths, comfy.utils): set COMFYUI_DIR, default G:/ComfyUi/ComfyUI.
"""
import importlib
import os
import subprocess
import sys
import tempfile
import types

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_DIR", "G:/ComfyUi/ComfyUI"))
import comfy.cli_args  # noqa: E402
comfy.cli_args.args.cpu = True
import folder_paths  # noqa: E402

pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
people = importlib.import_module("mpinodes.people")
FFMPEG = importlib.import_module("mpinodes.help_funcs").find_ffmpeg()
WORK = tempfile.mkdtemp(prefix="mpi_people_")
folder_paths.set_output_directory(WORK)

fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


N, H, W = 10, 96, 160      # 10 frames: one full chunk of 8 and a short one


def box(x0, x1, y0=20, y1=96):
    m = torch.zeros(N, H, W, dtype=torch.bool)
    m[:, y0:y1, x0:x1] = True
    return m


def track(*masks):
    """SAM3's own packing (comfy/ldm/sam3/tracker.py pack_masks)."""
    if not masks:
        return {"packed_masks": None, "orig_size": (H, W), "n_frames": N}
    m = torch.stack(masks, 1)
    packed = (m.view(*m.shape[:-1], -1, 8) * (1 << torch.arange(8))).sum(-1).byte()
    return {"packed_masks": packed, "orig_size": (H, W), "n_frames": N}


man, woman = box(10, 60), box(100, 140)
node = people.MpiPeopleKeep()

check(torch.equal(people.tracks_of(track(man, woman))[1], woman), "a SAM3 track unpacks to its masks")
check(node.check_lazy_status(False) == [], "off: no track is run")
check(node.check_lazy_status(True) == ["people"], "on: the people first")
check(node.check_lazy_status(True, track(man)) == [], "one person: the words are not looked for")
check(node.check_lazy_status(True, track(man, woman)) == ["named"], "two people: the words' track")

p, back, clear = node.doit(True, track(man, woman), track(woman))
check(back and clear and len(p["changed"]) == 1 and torch.equal(p["kept"][0], man), "the woman is named, the man is kept")
check(node.doit(True, track(man))[1:] == (False, True), "one person: clear, nobody to put back")
check(node.doit(True, track(man, woman), track())[1:] == (False, False), "nobody matches the words: not clear")
check(node.doit(True, track(man, woman), track(man, woman))[1:] == (False, True), "everybody named: clear, nobody to put back")
check(node.doit(True, track())[1:] == (False, False), "nobody found: not clear")
check(node.doit(False)[1:] == (False, False), "off: everything off")
check(node.doit(True, track(man, woman, box(0, 3, 0, 3)), track(woman))[0]["kept"].__len__() == 1, "a speck is not a person")

save = people.MpiDecodeSaveVideoPeople()
check(save.check_lazy_status(people=p) == ["film", "film_track"], "somebody stays: the decoded film and its track")
check(save.check_lazy_status(people=node.doit(True, track(man))[0]) == [], "nobody stays: neither")
check(save.check_lazy_status() == [], "no people wired: neither")

# The source is 0.2 everywhere, the film 0.8: what shows is read off the value.
src, film = torch.full((N, H, W, 3), 0.2), torch.full((N, H, W, 3), 0.8)
new_big, man_big = box(85, 150), box(5, 66)     # H3 painted both, and both bigger
out = torch.cat(list(people.put_back(film, src, p, people.tracks_of(track(man_big, new_big)))))
check(out.shape == film.shape, "every frame, the film's size")
check(float((out[:, 40:90, 12:58] - 0.2).abs().max()) < 0.02, "the kept man is the source's")
check(float((out[:, 40:90, 87:148] - 0.8).abs().max()) < 0.02, "the new character is the film's, to their edge")
check(float((out[:, :8, 100:] - 0.8).abs().max()) < 0.02, "the room away from the kept man is the film's")

over = torch.cat(list(people.put_back(film, src, p, people.tracks_of(track(man_big, box(50, 150))))))
check(float((over[:, 40:90, 52:58] - 0.8).abs().max()) < 0.02, "the new character in front of the kept man stays in front")
bare = torch.cat(list(people.put_back(film, src, p, [])))
check(float((bare[:, 40:90, 14:56] - 0.2).abs().max()) < 0.02, "a film whose people SAM3 cannot see still gets the man back")
check(float((bare[:, 40:90, 104:136] - 0.8).abs().max()) < 0.02, "... and never the old woman")

short = torch.cat(list(people.put_back(film, src[:9], p, [])))
check(len(short) == N and float((short[9] - 0.8).abs().max()) == 0, "a source one frame short: the last frame is the film's")

# A 160x96 film from a 160x120 source: the crop takes 12 rows off the top and bottom.
tall = torch.full((N, 120, W, 3), 0.2)
tall_man = torch.zeros(N, 120, W, dtype=torch.bool)
tall_man[:, 32:120, 10:60] = True
tall_people = {"changed": [torch.zeros(N, 120, W, dtype=torch.bool)], "kept": [tall_man], "size": (120, W)}
t_out = torch.cat(list(people.put_back(film, tall, tall_people, [])))[..., 0]
check(t_out.shape[1:] == (H, W) and float((t_out[:, 24:, 14:56] - 0.2).abs().max()) < 0.02, "a taller source is cropped to the film's shape")
check(float((t_out[:, :4, 20:50] - 0.8).abs().max()) < 0.3, "... its masks too")

audio = {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 44100}
res = save.doit(None, None, 24.0, "keep", True, audio, people=p, source=src, film=film, film_track=track(man_big, new_big))
path = res["result"][0]
raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
got = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
check(len(got) == N, f"the file holds every frame ({len(got)})")
check(abs(int(got[5, 60, 30, 0]) - 51) < 6 and abs(int(got[5, 60, 120, 0]) - 204) < 6, "the file shows the source's man and the film's character")
info = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
check("Audio: aac" in info, "the file has its sound")
check(res["ui"]["videos"][0]["filename"] == os.path.basename(path), "the app is told the file's name")

called = []
people.MpiDecodeSaveVideo.doit = lambda self, *a, **k: called.append((a, k)) or "parent"
check(save.doit("lat", "vae", 24.0, "x", True, None, people=node.doit(True, track(man))[0], source=src, num_frames=7, start_frame=0) == "parent"
      and called[0] == (("lat", "vae", 24.0, "x", True, None), {"num_frames": 7, "start_frame": 0}), "nobody to keep: the streamed decode, as before")

print("\n" + ("ALL OK" if not fails else f"{len(fails)} FAILED"))
sys.exit(bool(fails))

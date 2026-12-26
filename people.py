"""Change ONE person in a clip, keep the others (Cubric Studio MPI-2067, the Video Edit Flow's Swap the person).

A short H3 swap keeps time with its clip only without the extra end frames, and then H3 often paints the new character
on EVERYBODY (a cafe clip: both people on 6 of 6 runs). The film being in time, the others can come back from the clip:

- MpiPeopleKeep reads two SAM3 tracks of the SOURCE (everybody, and the people the user's words name) and says who stays.
- MpiDecodeSaveVideoPeople is MpiDecodeSaveVideo that, when somebody stays, lays them back over the film from the source.

Who is who: the 'person' track that lies on the words' track is named (IoU 0.99 against 0.0 for the other on two clips);
the same person in the film is the track that lies on them (0.82-0.89), even when both came back as the same man.
Only the kept people are laid back, not the room: a hat, a sword or a cloak on the new character stays H3's.

Its own module, as decode_save.py is: Cubric Studio's engine-drift check reads a changed helper as a change to every
class in the file.
"""
import os
import subprocess
import tempfile
import threading

import torch  # type: ignore
import torch.nn.functional as F  # type: ignore

from .decode_save import MpiDecodeSaveVideo, _save_video_cmd

MIN_AREA = 0.002       # a track under this share of the picture (mean over the clip) is not a person to keep or change
NAMED_SHARE = 0.5      # a person is named when this much of their track lies inside the words' track
SAME_IOU = 0.2         # a film track is a source person when they overlap at least this much
GROW, SOFT = 24, 10    # px at a 1024 px long side: the kept person's surround and how softly it ends
EDGE = 2               # the same, around the new character and the source's old one
CHUNK = 8


def unpack(packed):
    """SAM3's bit-packed masks [*, H, W/8] uint8 as bool [*, H, W] (comfy/ldm/sam3/tracker.py unpack_masks)."""
    bits = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=packed.device)
    return (packed.unsqueeze(-1) & bits).bool().view(*packed.shape[:-1], -1)


def tracks_of(track):
    """A SAM3_TRACK_DATA's objects, each bool [N, h, w] on the CPU; [] when it found nothing."""
    packed = None if track is None else track.get("packed_masks")
    if packed is None:
        return []
    packed = packed.cpu()
    return [t for t in (unpack(packed[:, i]) for i in range(packed.shape[1])) if t.float().mean() >= MIN_AREA]


def _iou(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


def sort_people(people, named):
    """(changed, kept): the source's person tracks split by the words' tracks."""
    if not named:
        return [], list(people)
    words = torch.stack(named).any(0)
    changed, kept = [], []
    for p in people:
        n = min(len(p), len(words))
        share = float((p[:n] & words[:n]).sum()) / max(1.0, float(p[:n].sum()))
        (changed if share >= NAMED_SHARE else kept).append(p)
    return changed, kept


def match_film(film, changed, kept):
    """The film's person tracks as (new, old): lying on a changed source person, or on a kept one."""
    new, old = [], []
    for t in film:
        a = max((_iou(t, p) for p in changed), default=0.0)
        b = max((_iou(t, p) for p in kept), default=0.0)
        if max(a, b) >= SAME_IOU:
            (new if a >= b else old).append(t)
    return new, old


def _union(tracks, start, stop, like):
    """The tracks' union on frames start..stop, bool [n, h, w]; empty masks where there is none or it has ended."""
    out = torch.zeros((stop - start, *like), dtype=torch.bool)
    for t in tracks:
        part = t[start:stop]
        out[: len(part)] |= part
    return out


def _blur(m, sigma):
    """Gaussian blur of [n, H, W] in 0..1."""
    r = max(1, int(round(3 * sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    k = k / k.sum()
    m = F.pad(m[:, None], (r, r, r, r), mode="replicate")
    return F.conv2d(F.conv2d(m, k[None, None, None, :]), k[None, None, :, None])[:, 0]


def _grow(m, r):
    """[n, H, W] in 0..1, grown by r px (a square: it is blurred afterwards)."""
    m = F.max_pool2d(m[:, None], (1, 2 * r + 1), 1, (0, r))
    return F.max_pool2d(m, (2 * r + 1, 1), 1, (r, 0))[:, 0]


def keep_alpha(kept_src, kept_film, old, new):
    """How much of the SOURCE shows, [n, H, W] in 0..1. All four in 0..1 at the film's size:
    the kept people on the source and on the film, the changed people on the source (`old`) and on the film (`new`).

    The kept people and a soft surround (H3's version of them may be bigger). Never where the new character stands, and
    never where the source shows the old one: there the film is the only right picture."""
    scale = max(kept_src.shape[-2:]) / 1024
    grow, soft, edge = max(2, round(GROW * scale)), max(1.0, SOFT * scale), max(1, round(EDGE * scale))
    zone = _blur(_grow(torch.maximum(kept_src, kept_film), grow), soft)
    film_only = torch.maximum(_grow(old, edge) * (1 - kept_src), _grow(new, edge))
    block = _blur(film_only, float(edge))
    return (zone * (1 - block)).clamp(0, 1)


def put_back(film, source, people, film_tracks):
    """The film with the kept people laid back, a few frames at a time: [n, H, W, 3] in 0..1 on the CPU."""
    from .kj.image import MpiImageResize

    def scaled(m, to):
        return F.interpolate(m[:, None].float(), size=to, mode="bilinear", align_corners=False)[:, 0]

    def cropped(images, method):
        # The very crop the model's reference clip took (Mpi Image Resize, crop, centre).
        return MpiImageResize().resize(images, w, h, method, "crop", "0, 0, 0", "center", 1, "cpu")[0]

    n, h, w = film.shape[:3]
    changed, kept = people["changed"], people["kept"]
    new, old_kept = match_film(film_tracks, changed, kept)
    print(f"[MpiDecodeSaveVideoPeople] {len(kept)} kept, laid back over {len(old_kept)} of the film's {len(film_tracks)} people")
    size, like = tuple(people["size"]), kept[0].shape[-2:]
    film_like = film_tracks[0].shape[-2:] if film_tracks else like
    for i in range(0, n, CHUNK):
        part = film[i:i + CHUNK, ..., :3].cpu().float()
        src = source[i:i + len(part), ..., :3]
        m = len(src)
        if m:
            masks = [scaled(_union(t, i, i + m, like), size) for t in (kept, changed)]
            kept_src, old, _ = cropped(torch.stack([*masks, masks[1]], -1), "bilinear").clamp(0, 1).unbind(-1)
            a = keep_alpha(kept_src, scaled(_union(old_kept, i, i + m, film_like), (h, w)), old,
                           scaled(_union(new, i, i + m, film_like), (h, w)))[..., None]
            part = torch.cat([part[:m] * (1 - a) + cropped(src, "lanczos").float() * a, part[m:]])
        yield part


class MpiPeopleKeep:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off = neither track is run; every output is off."}),
                "people": ("SAM3_TRACK_DATA", {"lazy": True, "tooltip": "SAM3 Video Track of the source with the text 'person'."}),
                "named": ("SAM3_TRACK_DATA", {"lazy": True, "tooltip": "SAM3 Video Track of the source with the user's words for who changes. Only run when the clip holds two people or more."}),
            },
        }

    RETURN_TYPES = ("MPI_PEOPLE", "BOOLEAN", "BOOLEAN")
    RETURN_NAMES = ("people", "put_back", "clear")
    FUNCTION = "doit"
    CATEGORY = "MpiNodes/Video"
    DESCRIPTION = (
        "Who changes and who stays in a clip. `clear` = it is plain who changes: one person, or the words name some or "
        "all of the people. Off when SAM3 finds nobody, or several people and none the words name. `put_back` = "
        "somebody stays, for Mpi VAE Decode + Save Video (Keep People)."
    )

    def check_lazy_status(self, enabled, people=None, named=None):
        if not enabled:
            return []
        if people is None:
            return ["people"]
        return ["named"] if named is None and len(tracks_of(people)) > 1 else []

    def doit(self, enabled, people=None, named=None):
        found = tracks_of(people) if enabled else []
        if len(found) < 2:
            print(f"[MpiPeopleKeep] {len(found)} people in the clip" if enabled else "[MpiPeopleKeep] off")
            return ({"changed": found, "kept": []}, False, len(found) == 1)
        changed, kept = sort_people(found, tracks_of(named))
        print(f"[MpiPeopleKeep] {len(found)} people in the clip: {len(changed)} named, {len(kept)} not")
        clear = bool(changed)
        return ({"changed": changed, "kept": kept if clear else [], "size": people["orig_size"]}, clear and bool(kept), clear)


class MpiDecodeSaveVideoPeople(MpiDecodeSaveVideo):
    @classmethod
    def INPUT_TYPES(cls):
        types = MpiDecodeSaveVideo.INPUT_TYPES()
        types["optional"] = {
            **types["optional"],
            "people": ("MPI_PEOPLE", {"tooltip": "From Mpi People Keep. Nobody to keep = this is Mpi VAE Decode + Save Video."}),
            "source": ("IMAGE", {"tooltip": "The source clip, any size: cropped to the film's shape as Mpi Image Resize crops (centre)."}),
            "film": ("IMAGE", {"lazy": True, "tooltip": "The decoded film, already cut to the frames to save. Only asked for when somebody is kept."}),
            "film_track": ("SAM3_TRACK_DATA", {"lazy": True, "tooltip": "SAM3 Video Track of `film` with the text 'person'."}),
        }
        return types

    DESCRIPTION = (
        "Mpi VAE Decode + Save Video that keeps the people nobody asked to change: they are laid back over the film from "
        "the source, softly, behind the new character where the two meet. The film must be in time with the source."
    )

    def check_lazy_status(self, people=None, film=None, film_track=None, **_):
        if not (people and people["kept"]):
            return []
        return [n for n, v in (("film", film), ("film_track", film_track)) if v is None]

    def doit(self, samples, vae, fps, filename_prefix="MpiVideo", use_audio=True, audio=None, people=None, source=None,
             film=None, film_track=None, **decode):
        if not (people and people["kept"]) or source is None or film is None:
            return super().doit(samples, vae, fps, filename_prefix, use_audio, audio, **decode)
        import comfy.model_management as mm  # type: ignore
        import folder_paths  # type: ignore
        from .help_funcs import find_ffmpeg
        from .video import _audio_has_samples, _write_wav
        from .vram import _clear_vram

        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError("[MpiDecodeSaveVideoPeople] no ffmpeg found (imageio-ffmpeg bundle / VHS_FORCE_FFMPEG_PATH / PATH all failed).")
        n, h, w = film.shape[:3]
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory(), w, h)
        name = f"{filename}_{counter:05}.mp4"
        out_path = os.path.join(folder, name)
        wav, proc, ok, err = None, None, False, []
        try:
            if use_audio and _audio_has_samples(audio):
                wav = tempfile.mktemp(suffix=".wav")
                _write_wav(audio["waveform"], audio["sample_rate"], wav)
            proc = subprocess.Popen(_save_video_cmd(ffmpeg, w, h, fps, out_path, wav_path=wav, n_frames=n),
                                    stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            drain = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
            drain.start()
            try:
                for part in put_back(film, source, people, tracks_of(film_track)):
                    mm.throw_exception_if_processing_interrupted()
                    proc.stdin.write(part.clamp(0, 1).mul(255).round().to(torch.uint8).contiguous().numpy().tobytes())
                proc.stdin.close()
            except BrokenPipeError:
                pass  # ffmpeg died early; its stderr below has the real reason
            code = proc.wait()
            drain.join()
            if code != 0:
                raise RuntimeError(f"[MpiDecodeSaveVideoPeople] ffmpeg failed:\n{(err[0] if err else b'').decode('utf-8', 'replace')[-2000:]}")
            ok = True
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            if wav and os.path.exists(wav):
                os.remove(wav)
            if not ok and os.path.exists(out_path):
                os.remove(out_path)  # a stopped or failed run leaves no half file
        _clear_vram()
        return {
            "ui": {"videos": [{"filename": name, "subfolder": subfolder, "type": "output", "format": "video/mp4"}]},
            "result": (out_path,),
        }

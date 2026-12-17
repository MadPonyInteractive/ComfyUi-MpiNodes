"""Video file in, video file out, a chunk of frames in RAM at a time (MPI-1397, MPI-1418).

A ComfyUI IMAGE is one tensor holding the whole clip, so Load Video -> <op> -> Save Video holds
every frame in RAM, several times over once an op makes it bigger (RIFE x2 asked a user's PC for
72 GB, a 4x model upscale for 99 GB). The streaming nodes do the decode and the encode themselves
through this class: ffmpeg decodes rgb24 frames to a pipe, the node reads a chunk, works on it,
and writes the result to the encoder's pipe. The source's audio is copied back at the end, cut to
the new video's length (MPI-1603: never re-encoded, so a chain of video ops costs the sound nothing).

    with VideoStream("MpiRifeVideo", path, out_w, out_h, out_fps, filename_prefix) as vs:
        while (chunk := vs.read(n)) is not None:
            vs.write(work(chunk))
        result = vs.finish()

Leaving the `with` early (Stop, an error) kills both ffmpeg children and removes the temp file.
"""
import os
import subprocess
import tempfile
import threading

import folder_paths  # type: ignore
import numpy as np
import torch

from .help_funcs import find_ffmpeg, video_has_audio_stream
from .video import AUDIO_BITRATE, _audio_has_samples, _decode_cmd, _probe_video_meta, _write_wav


def _drain(stream, sink):
    """Read a pipe to the end on a thread, so a chatty ffmpeg never blocks on a full stderr."""
    t = threading.Thread(target=lambda: sink.append(stream.read()), daemon=True)
    t.start()
    return t


def _tail(chunks):
    return (chunks[0] if chunks else b"").decode("utf-8", "replace")[-2000:]


def _audio_codec(ffmpeg, path):
    """Codec name of the first audio stream ("aac", "opus", ...), read off `ffmpeg -i`'s stream dump."""
    err = subprocess.run([ffmpeg, "-hide_banner", "-i", path], capture_output=True).stderr.decode("utf-8", "replace")
    for line in err.splitlines():
        if "Audio:" in line:
            return line.split("Audio:", 1)[1].split()[0].strip(",")
    return None


def probe(tag, path):
    """(ffmpeg, w, h, fps) of a source video, or a RuntimeError naming the node."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(f"[{tag}] no ffmpeg found (imageio-ffmpeg bundle / VHS_FORCE_FFMPEG_PATH / PATH all failed).")
    w, h, fps = _probe_video_meta(ffmpeg, path)
    if not w or not h:
        raise RuntimeError(f"[{tag}] could not read the video size of {os.path.basename(path)}.")
    return ffmpeg, w, h, fps


class VideoStream:
    def __init__(self, tag, path, out_w, out_h, out_fps, filename_prefix, decode_args=None, force_rate=0.0,
                 audio=None, alpha=False):
        """`decode_args`: extra output options for the decode (MpiRepairCadence passes
        `-fps_mode passthrough`, so frame i is the file's frame i, never a duplicate ffmpeg made).
        `force_rate` > 0: the frames are read re-timed to that rate, the loaders' own `fps` filter, so frame i is
        Mpi Load Video force_rate's frame i (Lip Sync works at 24 fps, MPI-538).
        `audio` (an AUDIO): this sound goes on the result instead of the source's, padded with silence or cut to
        the picture (Lip Sync ships the new voice, not the clip's). An AUDIO with no samples = no sound.
        `alpha`: write_u8() takes RGBA and the result is a transparent .webm (VP9 yuva420p, Opus sound), Mpi Save
        Video's alpha encode (the Video cut-out Flow, Cubric Studio MPI-2000)."""
        self.tag = tag
        self.path = path
        self.ffmpeg, self.w, self.h, self.fps = probe(tag, path)
        self.out_w, self.out_h, self.out_fps = int(out_w), int(out_h), out_fps
        self.filename_prefix = filename_prefix
        self.decode_args = list(decode_args or [])
        self.force_rate = float(force_rate or 0.0)
        self.audio = audio
        self.alpha = bool(alpha)
        self.ext = "webm" if self.alpha else "mp4"
        self.written = 0

    def __enter__(self):
        full_output_folder, filename, counter, self.subfolder, _ = folder_paths.get_save_image_path(
            self.filename_prefix, folder_paths.get_output_directory(), self.out_w, self.out_h)
        self.name = f"{filename}_{counter:05}.{self.ext}"
        self.out_path = os.path.join(full_output_folder, self.name)
        if self.audio is not None:
            self.has_audio = _audio_has_samples(self.audio)
        else:
            self.has_audio = video_has_audio_stream(self.path)
        # With audio the frames go to a temp mp4 first: its length is only known at the end, and
        # finish() cuts or pads the audio to it.
        self.video_path = (tempfile.mktemp(suffix=f".{self.ext}", dir=full_output_folder) if self.has_audio
                           else self.out_path)

        dec_cmd = _decode_cmd(self.ffmpeg, self.path, self.force_rate)
        if self.decode_args:  # output options go after `-i <file>`, before the rawvideo ones
            dec_cmd = dec_cmd[:3] + self.decode_args + dec_cmd[3:]
        self.dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if self.alpha:
            # Mpi Save Video's alpha encode: VP9 is the codec the app's player shows alpha from.
            codec = ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                     "-crf", "20", "-b:v", "0", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4"]
        else:
            codec = ["-c:v", "libx264", "-pix_fmt", "yuv420p",
                     "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",  # libx264/yuv420p need even dimensions
                     "-preset", "fast", "-crf", "18", "-movflags", "+faststart"]
        self.enc = subprocess.Popen([
            self.ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgba" if self.alpha else "rgb24",
            "-s", f"{self.out_w}x{self.out_h}", "-r", f"{self.out_fps:g}", "-i", "-",
            *codec, self.video_path,
        ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.dec_err, self.enc_err = [], []
        self.drains = [_drain(self.dec.stderr, self.dec_err), _drain(self.enc.stderr, self.enc_err)]
        return self

    def read(self, n):
        """Up to n source frames as float32 [n, 3, h, w] in 0..1, or None at the end."""
        chunk = self.read_u8(n)
        return None if chunk is None else chunk.permute(0, 3, 1, 2).to(torch.float32).div(255)

    def read_u8(self, n):
        """Up to n source frames as the decoder's uint8 [n, h, w, 3], or None at the end."""
        frame_bytes = self.w * self.h * 3
        buf = self.dec.stdout.read(frame_bytes * n)
        n = len(buf) // frame_bytes
        if n == 0:
            return None
        return torch.from_numpy(np.frombuffer(buf[: n * frame_bytes], dtype=np.uint8).reshape(n, self.h, self.w, 3).copy())

    def write(self, frames):
        """Encode float [n, 3, out_h, out_w] frames in 0..1."""
        self.write_u8(frames.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1))

    def write_u8(self, frames):
        """Encode uint8 [n, out_h, out_w, 3] frames ([n, out_h, out_w, 4] RGBA with `alpha`)."""
        data = frames.contiguous().cpu().numpy()
        try:
            self.enc.stdin.write(data.tobytes())
        except BrokenPipeError:
            # The encoder died mid-write; its own stderr says why.
            self.enc.wait()
            raise RuntimeError(f"[{self.tag}] ffmpeg encode failed:\n{_tail(self.enc_err)}")
        self.written += len(frames)

    def finish(self):
        """Close the encode, mux the audio back, and return the node's {"ui", "result"}."""
        if self.written == 0:
            raise RuntimeError(f"[{self.tag}] ffmpeg decoded no frames from {os.path.basename(self.path)}:\n{_tail(self.dec_err)}")
        self.enc.stdin.close()
        if self.dec.wait() != 0:
            raise RuntimeError(f"[{self.tag}] ffmpeg decode failed:\n{_tail(self.dec_err)}")
        if self.enc.wait() != 0:
            raise RuntimeError(f"[{self.tag}] ffmpeg encode failed:\n{_tail(self.enc_err)}")
        # A .webm carries Opus, never AAC (Mpi Save Video's alpha encode); faststart is an mp4 option.
        enc_audio = ["-c:a", "libopus", "-b:a", "160k"] if self.alpha else ["-c:a", "aac", "-b:a", AUDIO_BITRATE]
        faststart = [] if self.alpha else ["-movflags", "+faststart"]
        if self.has_audio and self.audio is not None:
            duration = self.written / self.out_fps
            wav = tempfile.mktemp(suffix=".wav")
            try:
                _write_wav(self.audio["waveform"], self.audio["sample_rate"], wav)
                # The same encode Mpi Save Video makes of an AUDIO: padded with silence, cut to the picture.
                mux = subprocess.run([self.ffmpeg, "-y", "-i", self.video_path, "-i", wav, "-map", "0:v", "-map", "1:a",
                                      "-c:v", "copy", *enc_audio, "-af", "apad",
                                      "-t", f"{duration:.6f}", *faststart, self.out_path],
                                     capture_output=True)
            finally:
                if os.path.exists(wav):
                    os.remove(wav)
            if mux.returncode != 0:
                raise RuntimeError(f"[{self.tag}] ffmpeg audio mux failed:\n{mux.stderr.decode('utf-8', 'replace')[-2000:]}")
        elif self.has_audio:
            duration = self.written / self.out_fps
            head = [self.ffmpeg, "-y", "-i", self.video_path, "-i", self.path, "-map", "0:v", "-map", "1:a:0", "-c:v", "copy"]
            tail = ["-t", f"{duration:.6f}", *faststart, self.out_path]
            # An AAC track is untouched, so its packets are COPIED: every lossy re-encode stacks another
            # generation of loss on the clip (extend -> interpolate -> upscale was audible, MPI-1603).
            # A copied track is only cut, never padded. Any other codec is encoded once: ffmpeg will
            # put e.g. Vorbis into an mp4 without complaint, and the app's player cannot play it.
            if not self.alpha and _audio_codec(self.ffmpeg, self.path) == "aac":
                mux = subprocess.run(head + ["-c:a", "copy"] + tail, capture_output=True)
            else:
                mux = subprocess.run(head + enc_audio + ["-af", "apad"] + tail, capture_output=True)
            if mux.returncode != 0:
                raise RuntimeError(f"[{self.tag}] ffmpeg audio mux failed:\n{mux.stderr.decode('utf-8', 'replace')[-2000:]}")
        return {
            "ui": {"videos": [{"filename": self.name, "subfolder": self.subfolder, "type": "output", "format": f"video/{self.ext}"}]},
            "result": (self.out_path,),
        }

    def __exit__(self, *exc):
        for proc in (self.dec, self.enc):
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        for t in self.drains:
            t.join()
        if self.has_audio and os.path.exists(self.video_path):
            os.remove(self.video_path)
        return False

#!/usr/bin/env python3
"""Makes movies for MovieTime, from anything ffmpeg can read.

  movietime.py encode MOVIE.mp4 [-o MOVIE.mtv] [--start 1:23:00] [--end 1:26:00] [--bands 3] ...
  movietime.py preview MOVIE.mtv [-o MOVIE.preview.mp4]    what the Picocomputer will show, to watch here
  movietime.py info MOVIE.mtv

Needs ffmpeg, and numpy (pip install numpy).

How a picture is stored: in cells of 4x4 pixels. The screen has 2 to 5 bands, one below the other, and each
band has 256 tiles of its own, made for this very picture. A cell says which tile it shows. The tiles are
in 256 colors, from a palette that's also made for this picture. This is vector quantization, as in Cinepak,
but the VGA does the decoding. docs/format.md has the layout of the file.
"""

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

# One thread each, as there's a process for every core
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

MAGIC, VERSION = b"MTV1", 1
SECTOR = 512
CELL = 4
TILES = 256
HEADER = struct.Struct("<4s8BHHIII")  # and at 64 the title, at 128 a line about it
MAX_PART = 0x7FFFFFFF  # lseek() ends here
MAX_SLOT = 29696  # Two frames must fit in XRAM: FRAMES_SIZE in src/xram.h
WEIGHTS = np.sqrt(np.array([0.299, 0.587, 0.114], np.float32)) * math.sqrt(3)  # How well the eye sees R, G, B
DARK = 5  # Of the 32 grays, those that aren't tinted but dithered
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16 - 0.5


class Layout:
    """Where things are in a frame."""

    def __init__(self, cols, rows, bands, audio):
        self.cols, self.rows, self.bands, self.audio = cols, rows, bands, audio
        self.map_at = 512
        self.tiles_at = self.map_at + cols * rows
        self.audio_at = self.tiles_at + bands * TILES * CELL * CELL
        self.size = -(-(self.audio_at + audio) // SECTOR) * SECTOR
        self.edges = [i * rows // bands for i in range(bands + 1)]


# ---- Vector quantization ----


def nearest(x, codes):
    """The best code for each row of x, and the squared distances to all."""
    d = (codes * codes).sum(1)[None] - 2 * (x @ codes.T)
    d += (x * x).sum(1)[:, None]
    return d.argmin(1), d


def means(x, which, k):
    order = which.argsort(kind="stable")
    n = np.bincount(which, minlength=k)
    used = np.flatnonzero(n)
    starts = np.concatenate([[0], np.cumsum(n[used])[:-1]])
    out = np.zeros((k, x.shape[1]), np.float32)
    out[used] = np.add.reduceat(x[order], starts, axis=0) / n[used][:, None]
    return out, n


def seed_codes(x, k, random):
    codes = np.empty((k, x.shape[1]), np.float32)
    codes[0] = x.mean(0)
    d = ((x - codes[0]) ** 2).sum(1)
    have = 1
    while have < k:  # k-means++, some at a time
        n = min(max(1, have // 2), 32, k - have)
        total = d.sum()
        if total < 1e-3:
            codes[have:] = codes[0]
            break
        new = x[random.choice(len(x), n, p=d / total)]
        codes[have:have + n] = new
        d = np.minimum(d, np.maximum(nearest(x, new)[1].min(1), 0))
        have += n
    return codes


def refine(x, codes, rounds):
    for _ in range(rounds):
        which, d = nearest(x, codes)
        new, n = means(x, which, len(codes))
        empty = np.flatnonzero(n == 0)
        codes = np.where(n[:, None] > 0, new, codes)
        if len(empty):  # They go to the cells that are the furthest off
            worst = np.argsort(-d[np.arange(len(x)), which])[:len(empty)]
            codes[empty[:len(worst)]] = x[worst]
    return codes


# ---- Colors ----


def words(rgb5):
    rgb5 = rgb5.astype(np.uint16)
    return rgb5[:, 0] | rgb5[:, 1] << 6 | rgb5[:, 2] << 11 | 0x20


def gray_palette():
    """Grays in between the 32: some of the three colors are a step higher. The darkest are as they are, as there the
    tint can be seen."""
    steps = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 0, 1), (0, 1, 0), (0, 1, 1), (1, 1, 0)]
    colors = [(n + r, n + g, n + b) for n in range(31) for r, g, b in (steps if n >= DARK else steps[:1])] + [(31, 31, 31)]
    count = len(colors)
    colors = np.array(colors + [(0, 0, 0)] * (256 - len(colors)))
    luma = colors @ np.array([0.299, 0.587, 0.114]) * 255 / 31
    levels = np.arange(256)
    best = np.abs(levels[:, None] - luma[None, :count]).argmin(1)
    return colors, best.astype(np.uint8)


GRAYS, GRAY_OF = gray_palette()


class Encoder:
    """Keeps the tiles of the last picture, so that what doesn't move doesn't flicker."""

    def __init__(self, layout, gray, rounds):
        self.layout, self.gray, self.rounds = layout, gray, rounds
        self.random = np.random.default_rng(1)
        self.codes = [None] * layout.bands
        self.maps = [None] * layout.bands
        self.palette = None

    def cells(self, picture):
        """A picture as rows of 16 pixels, or of 48 values."""
        rows, cols = self.layout.rows, self.layout.cols
        if self.gray:
            x = picture.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
            return x.reshape(rows, CELL, cols, CELL).swapaxes(1, 2).reshape(rows * cols, -1)
        x = picture.astype(np.float32) * WEIGHTS
        return x.reshape(rows, CELL, cols, CELL, 3).swapaxes(1, 2).reshape(rows * cols, -1)

    def color(self, tiles, cut):
        """The palette, and the tiles in its colors."""
        if self.gray:
            tiles = tiles.reshape(-1, CELL * CELL)
            tiles = np.where(tiles < DARK * 255 / 31, tiles + BAYER.reshape(1, 16) * 4, tiles)
            return GRAYS, GRAY_OF[np.clip(np.rint(tiles), 0, 255).astype(int)]
        rgb = tiles.reshape(-1, CELL * CELL, 3) / WEIGHTS * (31 / 255)
        rgb = np.clip(rgb + BAYER.reshape(1, 16, 1) * 0.6, 0, 31).reshape(-1, 3)
        exact = np.rint(rgb)
        colors = np.unique(exact.astype(int) @ [1, 32, 1024])
        colors = np.stack([colors & 31, colors >> 5 & 31, colors >> 10], 1).astype(np.float32)
        if len(colors) <= 256:
            palette = np.zeros((256, 3), np.float32)
            palette[:len(colors)] = colors
        else:
            x = rgb[self.random.permutation(len(rgb))[:6000]] * WEIGHTS
            start = seed_codes(x, 256, self.random) if cut or self.palette is None else self.palette * WEIGHTS
            palette = np.clip(np.rint(refine(x, start, 6 if cut else 2) / WEIGHTS), 0, 31)
        self.palette = palette
        return palette, nearest(rgb * WEIGHTS, palette * WEIGHTS)[0]

    def frame(self, picture, cut):
        x = self.cells(picture)
        layout = self.layout
        size = x.shape[1]
        still = 1.5 ** 2 * size  # This far off is the same, to the eye
        for b in range(layout.bands):
            part = x[layout.edges[b] * layout.cols:layout.edges[b + 1] * layout.cols]
            old = self.codes[b]
            if cut or old is None:
                codes = refine(part, seed_codes(part, TILES, self.random), self.rounds + 4)
                which, _ = nearest(part, codes)
            else:
                codes = refine(part, old, self.rounds)
                same = ((codes - old) ** 2).sum(1) < still / 2
                codes[same] = old[same]
                which, d = nearest(part, codes)
                rows = np.arange(len(part))
                stay = d[rows, self.maps[b]] < d[rows, which] + still / 2
                which = np.where(stay, self.maps[b], which)
            self.codes[b], self.maps[b] = codes, which
        palette, tiles = self.color(np.concatenate(self.codes), cut)
        return (words(palette).astype("<u2").tobytes()
                + np.concatenate(self.maps).astype(np.uint8).tobytes()
                + tiles.astype(np.uint8).tobytes())


def encode_shot(args):
    shape, count, data, *rest = args
    pictures = np.frombuffer(data, np.uint8).reshape(count, *shape, 3)
    encoder = Encoder(*rest)
    return [encoder.frame(p, i == 0) for i, p in enumerate(pictures)]


def decode(layout, frame):
    """A frame back to a picture, as the VGA shows it."""
    palette = np.frombuffer(frame, "<u2", 256)
    rgb = np.stack([palette & 31, palette >> 6 & 31, palette >> 11], 1) * 255 // 31
    cells = np.frombuffer(frame, np.uint8, layout.cols * layout.rows, layout.map_at).astype(int)
    band = np.repeat(np.arange(layout.bands), np.diff(layout.edges) * layout.cols)
    tiles = np.frombuffer(frame, np.uint8, layout.bands * TILES * 16, layout.tiles_at).reshape(-1, 4, 4)
    x = tiles[band * TILES + cells].reshape(layout.rows, layout.cols, 4, 4).swapaxes(1, 2)
    return rgb[x.reshape(layout.rows * 4, layout.cols * 4)].astype(np.uint8)


# ---- ffmpeg ----


def run(*cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{cmd[0]} failed:\n{r.stderr[-2000:]}")
    return r


def seconds(text):
    value = 0.0
    for part in str(text).split(":"):
        value = value * 60 + float(part)
    return value


def clock(t):
    return f"{int(t) // 3600}:{int(t) // 60 % 60:02}:{int(t) % 60:02}"


def probe(path):
    data = json.loads(run("ffprobe", "-v", "error", "-of", "json", "-show_streams", "-show_format", path).stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if not video:
        sys.exit(f"{path} has no video")
    sar = Fraction(video.get("sample_aspect_ratio", "1:1").replace(":", "/")) if video.get(
        "sample_aspect_ratio", "0:1")[0] != "0" else Fraction(1)
    rate = video.get("avg_frame_rate", "0/0")
    if rate.endswith("/0") or rate.startswith("0"):
        rate = video["r_frame_rate"]
    return {
        "width": video["width"], "height": video["height"], "sar": sar, "fps": Fraction(rate),
        "duration": float(data["format"]["duration"]), "audio": any(s["codec_type"] == "audio" for s in data["streams"]),
    }


def find_crop(path, start, length, w, h):
    """The part without black bars: what any of 12 places in the movie needs."""
    def look(i):
        t = start + length * (i + 0.5) / 12
        r = run("ffmpeg", "-hide_banner", "-ss", t, "-t", 1, "-i", path, "-an", "-vf", "cropdetect=24:2:0", "-f", "null", "-")
        found = [line.split("crop=")[1].split()[0] for line in r.stderr.splitlines() if "crop=" in line]
        return [int(v) for v in found[-1].split(":")] if found else None

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        boxes = [b for b in pool.map(look, range(12)) if b and b[0] > 0 and b[1] > 0]
    if not boxes:
        return w, h, 0, 0
    x, y = min(b[2] for b in boxes), min(b[3] for b in boxes)
    return max(b[0] + b[2] for b in boxes) - x, max(b[1] + b[3] for b in boxes) - y, x, y


def frame_size(w, h):
    """The most cells that keep the shape."""
    aspect = w / h
    if abs(aspect / (4 / 3) - 1) < 0.03:
        return 320, 240
    if aspect > 4 / 3:
        return 320, max(1, round(320 / aspect / CELL)) * CELL
    return round(240 * aspect / CELL) * CELL, 240


# ---- Commands ----


def shots(pipe, shape, total, most, info):
    """Pieces of the movie to encode at the same time. Best cut where the movie is."""
    size = shape[0] * shape[1] * 3
    held, last, done = [], None, 0
    while done < total:
        data = pipe.read(size)
        if len(data) < size:
            break
        small = np.frombuffer(data, np.uint8).reshape(*shape, 3)[2::8, 2::8].astype(np.int16)
        if last is not None:
            changed = np.abs(small - last).mean()
            if changed > 18 or len(held) >= most:
                yield held
                held = []
        last = small
        contrast = small.mean(2).std()
        info["contrast"].append(float(contrast))
        held.append(data)
        done += 1
    if held:
        yield held


def encode(a):
    source = probe(a.input)
    start = seconds(a.start or 0)
    end = min(seconds(a.end), source["duration"]) if a.end else source["duration"]
    if end <= start:
        sys.exit("Nothing to encode: check --start and --end")
    fps = Fraction(a.fps).limit_denominator(1001) if a.fps else source["fps"]
    while fps > 31:
        fps /= 2
    if a.crop == "auto":
        crop = find_crop(a.input, start, end - start, source["width"], source["height"])
    elif a.crop == "none":
        crop = source["width"], source["height"], 0, 0
    else:
        crop = tuple(int(v) for v in a.crop.split(":"))
    width, height = frame_size(crop[0] * source["sar"], crop[1])

    bits, channels = a.bits, 2 if a.stereo else 1
    per_frame = max(1, round(a.rate / fps)) if source["audio"] and not a.silent else 0
    rate = round(per_frame * fps)
    bands = a.bands or 5
    while True:
        layout = Layout(width // CELL, height // CELL, bands, per_frame * channels * bits // 8)
        if layout.size <= MAX_SLOT:
            break
        if a.bands or bands == 1:
            sys.exit(f"A frame of {layout.size} bytes is too big: use fewer bands or less sound")
        bands -= 1
    total = int((end - start) * fps)
    output = Path(a.output or Path(a.input).with_suffix(".mtv").name)
    speed = layout.size * fps / 1024
    print(f"{output}: {width}x{height} at {float(fps):.3f} fps, {bands} bands, "
          + (f"sound {rate} Hz {bits} bits {'stereo' if a.stereo else 'mono'}" if per_frame else "no sound"))
    print(f"{layout.size} bytes a frame, {float(speed):.0f} KB/s, {total * layout.size / 2**20:.0f} MB, {clock(end - start)}")

    filters = [f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]}", f"fps={fps}"]
    if a.denoise:
        filters.append(f"hqdn3d={a.denoise}:{a.denoise}:{a.denoise * 1.5}:{a.denoise * 1.5}")
    if a.black:
        level = a.black / 255
        filters.append(f"colorlevels=rimin={level:.4f}:gimin={level:.4f}:bimin={level:.4f}")
    if a.vf:
        filters.append(a.vf)
    filters.append(f"scale={width}:{height}:flags=lanczos")
    span = ["-ss", start, "-t", end - start, "-i", a.input]
    video = subprocess.Popen([str(c) for c in ["ffmpeg", "-v", "fatal", *span, "-an", "-sn", "-vf", ",".join(filters), "-frames:v", total,
                              "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]], stdout=subprocess.PIPE)
    audio = None
    if per_frame:
        how = [] if a.loudness == "none" else ["-af", f"loudnorm=I={a.loudness}:TP=-1.5:LRA=11"]
        audio = subprocess.Popen([str(c) for c in ["ffmpeg", "-v", "fatal", *span, "-vn", "-sn", *how, "-ac", channels, "-ar", rate,
                                  "-f", "s16le" if bits == 16 else "u8", "-"]], stdout=subprocess.PIPE)
    gray = a.gray == "yes"
    if a.gray == "auto":
        gray = is_gray(a.input, start, end - start)
    print("Black and white" if gray else "Color")

    most = (MAX_PART - SECTOR) // layout.size  # frames in a file
    parts = -(-total // most)
    paths = [output if i == 0 else output.with_name(f"{output.stem}.{i + 1}{output.suffix}") for i in range(parts)]
    silence = b"\x80" if bits == 8 else b"\0"
    info = {"contrast": []}
    counts = [0] * parts
    began = time.time()
    done = 0
    file = None

    def write(frames):
        nonlocal done, file
        for body in frames:
            part, at = divmod(done, most)
            if at == 0:
                if file:
                    file.close()
                file = open(paths[part], "wb")
                file.write(bytes(SECTOR))
            if audio:
                body += audio.stdout.read(layout.audio).ljust(layout.audio, silence)
            file.write(body.ljust(layout.size, b"\0"))
            counts[part] += 1
            done += 1

    workers = a.jobs or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(workers) as pool:
        waiting = deque()
        for held in shots(video.stdout, (height, width), total, 240, info):
            job = ((height, width), len(held), b"".join(held), layout, gray, a.rounds)
            waiting.append(pool.submit(encode_shot, job))
            while len(waiting) > workers + 2 or (waiting and waiting[0].done()):
                write(waiting.popleft().result())
                speed = done / (time.time() - began)
                print(f"\r{done * 100 // total:3}%  {done} of {total} frames, {speed:.0f} a second, "
                      f"{clock((total - done) / speed)} to go  ", end="", flush=True)
        while waiting:
            write(waiting.popleft().result())
    if file:
        file.close()
    while video.stdout.read(1 << 20):  # To the end, as ffmpeg calls it an error if nobody listens
        pass
    if video.wait() or not done:
        sys.exit(f"\nffmpeg couldn't read the video. Its exit code was {video.returncode}")
    if audio:
        audio.stdout.close()
        audio.wait()

    # The picture for the menu: one with much contrast, not from the very start
    if a.poster:
        poster = int((seconds(a.poster) - start) * fps)
    else:
        low, high = done // 20, max(done // 20 + 1, done * 2 // 3)
        poster = low + int(np.argmax(info["contrast"][low:high]))
    poster = min(max(poster, 0), counts[0] - 1)
    name, year = name_and_year(Path(a.input).stem)
    title = a.title or name
    vsyncs = round(Fraction(60) / fps * 65536)
    flags = (1 if bits == 16 else 0) | (2 if channels == 2 else 0)
    for i in range(parts):
        if not counts[i]:
            continue
        head = HEADER.pack(MAGIC, VERSION, layout.cols, layout.rows, layout.bands, layout.size // SECTOR, flags,
                           i + 1, sum(c > 0 for c in counts), rate, layout.audio, vsyncs, counts[i], poster)
        head = head.ljust(64, b"\0") + text(title) + text(year if a.about is None else a.about)
        with open(paths[i], "r+b") as f:
            f.write(head.ljust(SECTOR, b"\0"))
        print(f"\r{paths[i]}: {counts[i]} frames, {os.path.getsize(paths[i]) / 2**20:.0f} MB{' ' * 40}")
    print(f"Took {clock(time.time() - began)}. To see it here: {sys.argv[0]} preview {output}")


def name_and_year(stem):
    """From a file's name, such as Some_Movie.1987.1080p. Titles inside of files are seldom better."""
    words = re.sub(r"[._]+", " ", stem).strip()
    m = re.match(r"(.+?)[ (\[]+((?:19|20)\d\d)\b", words)
    return (m[1], m[2]) if m else (words, "")


def text(s):
    return s.encode("cp437", "replace")[:63].ljust(64, b"\0")


def is_gray(path, start, length):
    """Whether it's black and white, from 8 pictures."""
    for i in range(8):
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start + length * (i + 0.5) / 8), "-i", str(path), "-frames:v", "1",
                            "-vf", "scale=64:48", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True)
        x = np.frombuffer(r.stdout, np.uint8).reshape(-1, 3).astype(int)
        if len(x) and np.percentile(x.max(1) - x.min(1), 98) > 12:
            return False
    return True


def read_header(path):
    with open(path, "rb") as f:
        head = f.read(SECTOR)
    if len(head) < SECTOR or head[:4] != MAGIC:
        sys.exit(f"{path} isn't a MovieTime movie")
    (_, version, cols, rows, bands, sectors, flags, part, parts, rate, audio, vsyncs, frames, poster) = HEADER.unpack_from(head)
    layout = Layout(cols, rows, bands, audio)
    assert layout.size == sectors * SECTOR
    name = [head[i:i + 64].split(b"\0")[0].decode("cp437") for i in (64, 128)]
    return {"layout": layout, "bits": 16 if flags & 1 else 8, "channels": 2 if flags & 2 else 1, "rate": rate, "part": part,
            "parts": parts, "fps": 60 * 65536 / vsyncs, "frames": frames, "poster": poster, "title": name[0], "about": name[1]}


def info(a):
    for path in a.input:
        m = read_header(path)
        y = m["layout"]
        print(f"{path}: {m['title']}" + (f" ({m['about']})" if m["about"] else ""))
        print(f"  {y.cols * 4}x{y.rows * 4}, {y.bands} bands, {m['fps']:.3f} fps, {m['frames']} frames, "
              f"{clock(m['frames'] / m['fps'])}, part {m['part']} of {m['parts']}")
        print(f"  sound: {m['rate']} Hz, {m['bits']} bits, {m['channels']} channels" if y.audio else "  no sound")
        print(f"  {y.size} bytes a frame, {y.size * m['fps'] / 1024:.0f} KB/s")


def preview(a):
    m = read_header(a.input)
    y = m["layout"]
    output = a.output or str(Path(a.input).with_suffix(".preview.mp4"))
    sound = Path(output).with_suffix(".tmp.raw")
    first = int(seconds(a.start or 0) * m["fps"])
    last = min(m["frames"], int(seconds(a.end) * m["fps"])) if a.end else m["frames"]
    try:
        with open(a.input, "rb") as f:
            if y.audio:
                with open(sound, "wb") as s:
                    for i in range(first, last):
                        f.seek(SECTOR + i * y.size + y.audio_at)
                        s.write(f.read(y.audio))
            hear = ["-f", "s16le" if m["bits"] == 16 else "u8", "-ar", m["rate"], "-ac", m["channels"], "-i", sound] if y.audio else []
            out = subprocess.Popen([str(c) for c in ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{y.cols * 4}x{y.rows * 4}",
                                    "-r", m["fps"], "-i", "-", *hear, "-vf", "scale=iw*3:ih*3:flags=neighbor", "-c:v", "libx264", "-crf", 14,
                                    "-pix_fmt", "yuv420p", "-c:a", "aac", output]], stdin=subprocess.PIPE)
            for i in range(first, last):
                f.seek(SECTOR + i * y.size)
                out.stdin.write(decode(y, f.read(y.size)).tobytes())
            out.stdin.close()
            if out.wait():
                sys.exit("ffmpeg couldn't write the preview")
    finally:
        sound.unlink(missing_ok=True)
    print(output)


def main():
    p = argparse.ArgumentParser(description="Makes movies for MovieTime.")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("encode", help="make a movie", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    e.add_argument("input")
    e.add_argument("-o", "--output")
    e.add_argument("--start", help="where to begin: seconds, m:ss or h:mm:ss")
    e.add_argument("--end")
    e.add_argument("--title")
    e.add_argument("--about", help="a second line for the menu; the year if it's in the file's name")
    e.add_argument("--poster", help="the time in the source of the menu's picture")
    e.add_argument("--bands", type=int, choices=range(1, 6), help="more look better, and need a faster drive; the most that fit if not given: 5, or 4 in stereo")
    e.add_argument("--fps", help="frames a second; the source's own if not given")
    e.add_argument("--rate", type=int, default=24000, help="the sound's samples a second, about")
    e.add_argument("--bits", type=int, default=16, choices=(8, 16))
    e.add_argument("--stereo", action="store_true")
    e.add_argument("--silent", action="store_true", help="no sound")
    e.add_argument("--loudness", default="-16", help="in LUFS, or none to leave it as it is")
    e.add_argument("--crop", default="auto", help="auto, none or w:h:x:y")
    e.add_argument("--gray", default="auto", choices=("auto", "yes", "no"))
    e.add_argument("--denoise", type=float, default=2, help="for film grain; 0 is off")
    e.add_argument("--black", type=int, default=8, help="what's darker than this, of 255, becomes black")
    e.add_argument("--vf", help="more of ffmpeg's video filters, such as eq=gamma=1.2")
    e.add_argument("--rounds", type=int, default=3, help="more is slower and a little better")
    e.add_argument("--jobs", type=int, help="how many processes; one less than the cores if not given")
    e.set_defaults(run=encode)
    v = sub.add_parser("preview", help="turn a movie back into an MP4")
    v.add_argument("input")
    v.add_argument("-o", "--output")
    v.add_argument("--start")
    v.add_argument("--end")
    v.set_defaults(run=preview)
    i = sub.add_parser("info", help="what's in a movie")
    i.add_argument("input", nargs="+")
    i.set_defaults(run=info)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()

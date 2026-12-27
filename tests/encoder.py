#!/usr/bin/env python3
"""tools/movietime.py: encodes a movie made by ffmpeg, and compares what the VGA would show with it."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = ROOT / ".venv/bin/python"
if PYTHON.exists() and "IN_VENV" not in os.environ:
    os.environ["IN_VENV"] = "1"
    os.execv(PYTHON, [PYTHON, *sys.argv])
sys.path.insert(0, str(ROOT / "tools"))
import numpy as np

import movietime

with tempfile.TemporaryDirectory() as d:
    for color in (True, False):
        hue = "" if color else ",hue=s=0"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"mandelbrot=s=640x360:r=25:end_scale=0.1{hue}", "-f", "lavfi", "-i",
                        "sine=500", "-t", "3", "-c:v", "libx264", "-crf", "8", f"{d}/a.mp4"], check=True)
        subprocess.run([sys.executable, ROOT / "tools/movietime.py", "encode", f"{d}/a.mp4", "-o", f"{d}/a.mtv", "--denoise", "0", "--black", "0", "--crop", "none"],
                       check=True, capture_output=True)
        m = movietime.read_header(f"{d}/a.mtv")
        y = m["layout"]
        assert m["frames"] == 75 and y.rows == 45 and abs(m["fps"] - 25) < 0.001 and m["rate"] == 24000, m
        data = Path(f"{d}/a.mtv").read_bytes()
        assert len(data) == 512 + 75 * y.size
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{d}/a.mp4", "-vf", "scale=320:180:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True).stdout
        source = np.frombuffer(raw, np.uint8).reshape(-1, 180, 320, 3).astype(float)
        worst = 99
        for i in range(0, 75, 6):
            shown = movietime.decode(y, data[512 + i * y.size:][:y.size]).astype(float)
            worst = min(worst, 10 * np.log10(255 ** 2 / ((shown - source[i]) ** 2).mean()))
        sound = np.frombuffer(data[512 + 30 * y.size + y.audio_at:][:y.audio], "<i2")
        print("color" if color else "gray", f"worst {worst:.1f} dB, sound peak {abs(sound).max()}")
        assert worst > (24 if color else 26)
        assert abs(sound).max() > 1000

    # Only some of it, where ffmpeg would make a frame or two more than fit in the time
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=640x344:r=24000/1001", "-f", "lavfi", "-i", "sine=500",
                    "-t", "6", f"{d}/b.mkv"], check=True)
    r = subprocess.run([sys.executable, ROOT / "tools/movietime.py", "encode", f"{d}/b.mkv", "-o", f"{d}/b.mtv", "--start", "1", "--end", "4"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    m = movietime.read_header(f"{d}/b.mtv")
    assert m["frames"] == 71 and m["rate"] == 24000 and abs(m["fps"] - 24000 / 1001) < 0.001, m

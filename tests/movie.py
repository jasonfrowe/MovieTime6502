"""What the tests share: movies made here, small ones, that say which frame is on the screen; and a way to run MovieTime."""

import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build/llvm-mos/release/MovieTime"
STATES = ["STOPPED", "LOADING", "PLAYING", "PAUSED", "ENDED", "FAILED"]


def movie(frames, fps=24, rate=24000, bands=3, rows=60, title="Test", part=1, parts=1, sound=True):
    """Every tile of frame n is n's low byte in one row, and its high byte in the next. Sound: a ramp."""
    per = round(rate / fps) * 2 if sound else 0
    cells = 80 * rows
    body = 512 + cells + bands * 4096
    size = -(-(body + per) // 512) * 512
    head = struct.pack("<4s8BHHIII", b"MTV1", 1, 80, rows, bands, size // 512, 1, part, parts, rate, per, round(60 / fps * 65536), frames, frames // 2)
    out = [(head.ljust(64, b"\0") + title.encode().ljust(64, b"\0")).ljust(512, b"\0")]
    for n in range(frames):
        frame = bytes([n & 255, n >> 8 | 0x20]) * 256 + bytes(cells + bands * 4096)
        out.append((frame + struct.pack("<h", n) * (per // 2)).ljust(size, b"\0"))
    return b"".join(out)


def symbols():
    out = {}
    nm = subprocess.run([Path.home() / ".rp6502/llvm-mos/bin/llvm-nm", BUILD / "MovieTime.elf"], capture_output=True, text=True).stdout
    for line in nm.splitlines():
        m = re.match(r"([0-9a-f]+) \w (\w+)$", line)
        if m:
            out[m[2]] = int(m[1], 16)
    return out


SYMBOLS = symbols()


class Script:
    """Collects commands, then runs them all. look() notes the player's state."""

    def __init__(self, files, args):
        self.files, self.args, self.lines = files, args, []

    def do(self, *lines):
        self.lines += lines
        return self

    def key(self, name, frames=6):
        return self.do(f"press {name}", "run 3", f"release {name}", f"run {frames}")

    def look(self):
        return self.do(f"dump {SYMBOLS['play']:#x} 24", f"dump xram:{0xEA00 + 4096 + 640 + 160 + 32 + 8 + 12:#x} 2")

    def run(self, *options):
        with tempfile.TemporaryDirectory() as folder:
            for name, data in self.files.items():
                (Path(folder) / name).write_bytes(data)
            (Path(folder) / "script").write_text("\n".join(self.lines) + "\n")
            r = subprocess.run([BUILD / "rp6502-emu", BUILD / "MovieTime.rp6502", "--mute", "--save-file", f"{folder}/x.sav", "--script", f"{folder}/script",
                                *options, "--", *[f"{folder}/{a}" for a in self.args]], capture_output=True, text=True, timeout=120)
        if r.returncode:
            sys.exit(f"The emulator says: {r.stdout[-1500:]}{r.stderr[-1500:]}")
        self.raw = r.stdout
        return self.raw


class Look:
    def __init__(self, a, b):
        x = bytes.fromhex(a)
        self.state = STATES[x[0]]
        self.frame, self.slots, self.mute, self.late, self.gaps, self.read, self.most, self.off = struct.unpack_from("<IB?HHHHh", x, 1)
        self.palette = int.from_bytes(bytes.fromhex(b), "little")

    def __repr__(self):
        return str(vars(self))


def looks(script, *options):
    """Runs it, and returns what each look() saw."""
    lines = [" ".join(re.findall(r"\b[0-9A-Fa-f]{2}\b", l.split(":")[-1])) for l in script.run(*options).splitlines()]
    joined = [l for l in lines if l]
    out, i = [], 0
    while i < len(joined):
        x = joined[i]
        i += 1
        while len(x.split()) < 24:
            x += " " + joined[i]
            i += 1
        out.append(Look(x, joined[i]))
        i += 1
    return out


def check(ok, what):
    if not ok:
        sys.exit(f"Wrong: {what}")

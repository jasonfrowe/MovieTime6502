#!/usr/bin/env python3
"""Movies play at their own speed, and the sound has no gaps: also when the drive is slow."""

from concurrent.futures import ThreadPoolExecutor

from movie import *

SLOW = SYMBOLS["test_read_ms"]


def play(case):
    fps, bands, rows, slow, seconds = case
    s = Script({"a.mtv": movie(int(fps * (seconds + 3)), fps, bands=bands, rows=rows)}, ["a.mtv"])
    s.do("run 20", f"poke {SLOW:#x} {slow}", "run 60").look()
    for _ in range(seconds):
        s.do("run 60").look()
    return looks(s)


CASES = [  # fps, bands, rows, ms a read takes, seconds
    (24, 3, 60, 0, 15), (24, 3, 60, 30, 15), (24, 3, 60, 36, 10), (25, 3, 45, 30, 10), (30, 2, 60, 24, 10),
    (24000 / 1001, 3, 60, 25, 10), (24, 4, 60, 30, 10), (24, 5, 60, 26, 15), (30, 5, 60, 24, 10), (15, 3, 60, 45, 10),
]
with ThreadPoolExecutor(4) as pool:
    for case, seen in zip(CASES, pool.map(play, CASES)):
        fps, slow, seconds = case[0], case[3], case[4]
        first, last = seen[0], seen[-1]
        took = last.frame - first.frame
        print(f"{case}: {took} frames, late {last.late}, gaps {last.gaps}, most {last.most} ms, off {[x.off for x in seen[::3]]}")
        check(last.state == "PLAYING", f"{case}: {last}")
        check(abs(took - fps * seconds) <= 1.5, f"{case}: {took} frames in {seconds} s")
        check(last.late == 0 and last.gaps == 0, f"{case}: {last}")
        size = 512 * -(-(512 + 80 * case[2] + case[1] * 4096 + round(24000 / fps) * 2) // 512)
        check(all(x.palette == (x.frame + 1) % x.slots * size for x in seen), f"{case}: another frame is on the screen")
        check(all(abs(x.off) < 320 for x in seen), f"{case}: the picture's off the sound")

# Too slow for the movie: it plays on, with gaps, and the picture stays with the sound
seen = play((24, 3, 60, 60, 12))
print("too slow:", seen[-1])
check(seen[-1].state == "PLAYING" and seen[-1].late > 10 and seen[-1].gaps > 5, f"too slow: {seen[-1]}")

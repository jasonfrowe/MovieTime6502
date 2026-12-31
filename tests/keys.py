#!/usr/bin/env python3
"""Pause, skipping, the next part, the end, and what isn't a movie."""

from movie import *

s = Script({"a.mtv": movie(2000, rows=45)}, ["a.mtv"])
s.do("run 90").look().key("space", 10).look().do("run 60").look().key("space", 60).look()
s.key("right", 30).look().key("left", 30).look().key("up", 30).look().key("5", 30).look().key("home", 30).look()
s.key("space", 10).key("9", 20).look().key("left", 20).look()
a, paused, still, on, right, left, up, half, home, nine, back = looks(s)
check(a.state == "PLAYING" and paused.state == "PAUSED", "pause")
check(still.frame == paused.frame, "it goes on while paused")
check(on.state == "PLAYING" and 20 <= on.frame - still.frame <= 26, f"after the pause: {still.frame} to {on.frame}")
check(on.gaps == 0 and on.late == 0, f"after the pause: {on}")
check(240 <= right.frame - on.frame <= 262, f"right: {on.frame} to {right.frame}")
check(-240 <= left.frame - right.frame <= -216, f"left: {right.frame} to {left.frame}")
check(1440 <= up.frame - left.frame <= 1465, f"up: {left.frame} to {up.frame}")
check(1000 <= half.frame <= 1020, f"5: {half.frame}")
check(home.frame <= 20, f"home: {home.frame}")
check(nine.state == "PAUSED" and nine.frame == 1800 and back.frame == 1560, f"while paused: {nine} {back}")

# Two parts, one after the other, and then the menu
s = Script({"a.mtv": movie(60, part=1, parts=2), "a.2.mtv": movie(100, part=2, parts=2)}, ["a.mtv"])
s.do("run 100").look().do("run 160").look().do("run 300").look()
one, two, end = looks(s)
check(one.state == "PLAYING" and 25 <= one.frame <= 45, f"part 1: {one}")
check(two.state == "PLAYING" and 20 <= two.frame <= 60, f"part 2: {two}")
check(end.state == "STOPPED", f"the end: {end}")

# A file that ends too early, and one that's something else
s = Script({"a.mtv": movie(100)[:900000]}, ["a.mtv"])
check(looks(s.do("run 300").look())[0].state == "STOPPED", "a short file")
s = Script({"a.mtv": bytes(3000)}, ["a.mtv"])
check(looks(s.do("run 100").look().key("q").do("wait exit 100"))[0].state == "STOPPED", "not a movie")

# From the menu, with no sound in it, and back
s = Script({"b.mtv": movie(300, sound=False), "c.mtv": movie(300), "x.txt": b"no"}, ["."])
s.do("run 60").key("enter", 60).look().key("escape", 30).look().key("down", 20).key("enter", 60).look().key("escape", 30).key("q").do("wait exit 100", "expect exit 0")
silent, menu, c = looks(s)
check(silent.state == "PLAYING" and 20 <= silent.frame <= 26, f"without sound: {silent}")
check(menu.state == "STOPPED" and c.state == "PLAYING", f"menu: {menu} {c}")

# The gamepad's menus: over a movie it holds it, and over the list it has QUIT. View and Home do nothing.
s = Script({"b.mtv": movie(900)}, ["."])
def pad(b, then=30):
    s.do(f"pad 0 press {b}", "run 3", f"pad 0 release {b}", f"run {then}")
s.do("pad 0 connect western sticks", "run 60")
pad("a", 60), pad("start"), s.look(), pad("start"), s.look(), pad("select"), pad("home"), pad("x"), s.look(), pad("start"), pad("b"), s.look()
pad("start"), pad("right"), pad("a"), s.look(), pad("start"), pad("b"), pad("start"), pad("down"), pad("a", 1)
s.do("wait exit 100", "expect exit 0")
got = [p.state for p in looks(s)]
check(got == ["PAUSED", "PLAYING", "PAUSED", "PLAYING", "STOPPED"], f"menus: {got}")
print("ok")

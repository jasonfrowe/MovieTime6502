# MovieTime

Plays movies with sound from a USB drive on the [Picocomputer 6502](https://picocomputer.github.io/): 320x240 or
320x180, in 256 colors a frame, at the movie's own speed.

![The menu, and Metropolis (1927) playing](images/screenshot.png)

You need firmware **0.44 or newer**. The tests run on 0.47. On hardware, an old USB stick plays the best quality without a late frame.

## Movies to try

[Sample movies](https://github.com/jasonfrowe/MovieTime6502/releases/tag/sample-movies): *Big Buck Bunny*, all of it (507 MB) or a minute
(48 MB). It's © 2008 Blender Foundation, [bigbuckbunny.org](https://www.bigbuckbunny.org),
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). At 30 frames a second it needs about 800 KB/s.

## Making a movie

On your computer, with [ffmpeg](https://ffmpeg.org/) and Python:

```
python3 -m venv .venv
.venv/bin/pip install numpy
.venv/bin/python tools/movietime.py encode Metropolis_1927.mp4 -o Metropolis.mtv --start 1:22:50 --end 1:26:00
.venv/bin/python tools/movietime.py preview Metropolis.mtv     # an MP4 of what the Picocomputer will show
```

Black bars are cut off, black and white is noticed, and quiet sound is made louder. A color film takes about half an hour on a Mac with 10
cores, black and white less. Useful options (`encode --help` has all):

| Option | |
|---|---|
| `--bands 5` | **Quality against speed.** 5 is about 660 KB/s, 4 is 560, 3 is 470, 2 is 370, for 4:3 at 24 frames a second. If not given, the most that fit: 5, or 4 in stereo. An old USB stick was fast enough for 5. If the player shows late frames or gaps, use fewer |
| `--fps 15` | Fewer frames, for a slow drive. If not given, the movie's own; 50 and 60 are halved |
| `--rate 24000 --bits 16 --stereo` | The sound. As shown, but mono if not given |
| `--title`, `--about`, `--poster 1:23:05` | What the menu shows: two lines and a picture. If not given, the name and the year in the file's name |
| `--denoise 2`, `--black 8`, `--vf eq=gamma=1.2` | For the picture: film grain, the darkest gray that's black, any filter of ffmpeg |

An hour takes 2.3 GB with 5 bands, 1.6 with 3. What's over 2 GB goes into more files, `NAME.2.mtv` and so on, which play as one.

## Playing

Copy the `.mtv` files and `MovieTime.rp6502` to the drive, and load the ROM. `MovieTime` takes a folder or a movie to begin with.

| | Keyboard | Gamepad |
|---|---|---|
| Choose, play | Arrows, Enter | D-pad, A |
| Folder above | Backspace | B |
| Pause | Space | A, X |
| 10 seconds | Left, Right | the same |
| 1 minute | Up (ahead), Down (back) | the same |
| 5 minutes | PgUp (back), PgDn (ahead) | L1, R1 |
| Tenths of the movie | 0-9 | |
| Numbers about the drive | I | Y |
| Back to the list | Esc | B |
| A menu: over the list it has QUIT, and a movie waits for it | M | Start |
| Quit at once | Q | |

## How fast is my drive?

Press **I** in a movie. `late` and `gaps` should stay 0, and `most` should stay under the time after `of`.

`MovieBench.rp6502` measures more. Load it in a folder with a `.mtv` in it; it writes `BENCH.TXT` there.

## Building

```
cmake --preset llvm-mos/Release
cmake --build --preset llvm-mos/Release
python3 tests/run.py
```

This makes `build/llvm-mos/release/MovieTime/MovieTime.rp6502`, and `MovieBench`. The [SDK's page](https://picocomputer.github.io/sdk.html)
says how to install llvm-mos.

[docs/format.md](docs/format.md) describes the files. `old/` has the first version, with its encoders and format (`.BIN`); this
version doesn't play those.

## License

MovieTime is free software under the [GNU General Public License, version 3](LICENSE).

These parts have licenses of their own:

- The titles' font is [Barlow](https://github.com/jpt/barlow), by the Barlow Project Authors: SIL Open Font License (`images/OFL.txt`).
- The small font and the SDK's files in `tools/` are the [Picocomputer](https://github.com/picocomputer/rp6502)'s, by Rumbledethumps: BSD-3-Clause (`images/BSD-3-Clause.txt`).

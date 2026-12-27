# MovieTime: plays movies with sound from USB on the Picocomputer 6502 (llvm-mos, C), and their encoder (Python)

HANDOFF.md has the current state: keep it up to date. README.md is the manual; `src/help.txt` and the last line of `src/osd.c` list
the keys too. docs/format.md is the file format: `tools/movietime.py`, `src/movie.h` and `tests/movie.py` all have it.

## Build / test
- `cmake --preset llvm-mos/Release`, then `cmake --build --preset llvm-mos/Release` -> `build/llvm-mos/release/MovieTime/` (`.rp6502`, `.elf`,
  `rp6502-emu`) and `MovieBench/`. llvm-mos is in `~/.rp6502/llvm-mos/bin`. New sources go in CMakeLists.txt.
- Update the SDK with `cmake -P tools/rp6502.cmake`.
- `python3 tests/run.py [names]`: 10 seconds. All must pass before a commit. `tests/movie.py` makes movies and reads the player's state;
  **it knows `play_t` and an XRAM address by offset**: change `play_t` or `xram_t`, change it.
- The encoder needs numpy (`.venv/`) and ffmpeg.
- In the emulator: `rp6502-emu MovieTime.rp6502 -- FOLDER_OR_MOVIE`. Its drive takes no time: it says nothing about speed. The tests set
  `test_read_ms` for a slow one.
- Movies are in `Movies/`, for personal use: never in Git or in a release. The exception: movies with a free
  license go in the release `sample-movies`, with their credit, never in Git. Commit and push only when the user says so.
- Hardware and OS docs: https://picocomputer.github.io/ The firmware's source is in `../rp6502`.

## Playing (`play.c`)
- **One call to the RIA at a time.** `RIA_OP_READ_XRAM` runs on its own while `RIA.busy` is set; until it's done nothing else may be
  asked: no `ria_attr_get()`, `xreg()`, files or PCM. XRAM (`RIA.rw0`, `xram0_...()`), `RIA.vsync`, keys and gamepads are fine. So
  `osd.c` only writes XRAM: it hides by moving its text off the canvas.
- **Its result goes first**: `ria_spin()` right after, before any other call replaces it.
- XRAM is a ring of slots, one frame with its sound in each: 2 for 5 bands (the default) or 4, 3 for 3. The one on the screen isn't read into.
- `play_vsync()` comes first after a vsync, as the frame must change before the VGA draws again (1.4 ms).
- The sound goes straight from XRAM to `PCM:`, which holds 4096 bytes: 85 ms at 24000 Hz, 16 bits. That's how long a read may stall.
- The clock is the vsync. `compare()` measures how far the sound is from the picture, and moves the picture.
- Pausing empties the sound's buffer; going on starts at the frame on the screen.

## The screen
- Canvas 640x480, or 640x360 for wide movies; the movie is doubled. Plane 0 the movie, 1 text, 2 the bar and the menu's title.
- `xram.h` has the map. In the menu, most of it is one frame (the movie's picture), the text and the title's font, which is read from
  the ROM each time as movies play over it.
- The leftmost pixel is in the high bits of a byte. The old encoders had it the other way round.

## The encoder (`tools/movietime.py`)
- Each band has 256 tiles from k-means, which begins with the last frame's tiles. Tiles and cells stay as they were if they're nearly
  right: that's against flicker. A cut starts anew. Shots are encoded at the same time, one for each core.
- Reads are at multiples of 512 bytes, so that FatFs reads straight into XRAM.

## llvm-mos
- It can get `if (x)` wrong for a `uint16_t`: `../RP6502_MusicTime/docs/llvm-mos-bug/`. The test `compiler` looks for it.
- Programs need `__argv_mem()` to get arguments.

## Style
- Comments say why, briefly. Follow the code around them.

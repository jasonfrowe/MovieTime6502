# Handoff

## State (2026-12-27)
- Version 2.0: a new player, encoder and file format; SDK 0.47. All tests pass in the emulator.
- **The drive, measured on hardware** (MovieBench, an old and poor USB stick, 33 MB file): 1150 KB/s, also with sound playing, without a
  gap. A frame of 3 bands takes 17 ms and at most 19, of the 41.7 there are. The very first reads took up to 133 ms. Not reading at a sector
  costs 1%. Going to the end of the file took 47 ms.
- So **XRAM is the limit, not the drive**: two frames must fit in 59904 bytes. That's 5 bands (28160 bytes, 660 KB/s, about 24 ms).
  Each band more is worth about 0.7 dB. But 3 bands leave room for 3 frames, which makes up for a slower read.
- **5 bands play on hardware** with that stick: 45 seconds in, read 24 ms, most 26 of 41, late 0, gaps 0, drift -80.
- The user says the sound is clean, and 5 bands look better than 3: so 5 is the default.
- **A whole color movie plays on hardware**: Big Buck Bunny, 10:34, 320x180, 30 fps, 5 bands, 780 KB/s. The user says it works great, but
  gave no numbers.
- It's in the GitHub release `sample-movies`, with a clip of a minute (frames 2398-4199). Only their headers were changed, for the title
  and the credit. That release isn't "Latest", so its link stays when the player has a new version. The menu's second line shows 53
  characters.
- The first version is in `old/`. The branch `origin/v3c-compact-tiles` halved the old format with an opcode added to the firmware
  (0x2F, `read_xram_split`); the new format needs less and looks better on the firmware as it is, so nothing was taken from there.
- Metropolis is 320x240, 24 fps, black and white. 90 seconds of it with 2, 3, 4 and 5 bands are in `Movies/test/`.

## Next: hardware
1. A long movie, over 1 GB.
2. Look for: lines or flicker (80 tiles of 4x4 across at 640 pixels may be too much work for the VGA; a 320x240 canvas without doubling is
   half of it), tearing, the sound against the picture, clicks.

## Open questions
- Seeking far in files over 1 GB: on FAT32 the time grows with the clusters to pass, so 47 ms for 33 MB could be 3 seconds for 2 GB, if
  the stick has the same small clusters. Big clusters should help. To be tried with a long movie.
- Color: 3 minutes of a real movie are encoded (320x172, 23.976 fps, 5 bands, 623 KB/s) and look good in a decoded picture. The user
  is happy with it, but gave no numbers from hardware. Color encodes at about 70 frames a second, so a film takes half an hour; black and white is about 4 times as fast.

## Ideas
- Subtitles from .srt. Metropolis' titles are in German.
- Going on where one stopped.
- Fewer bytes when little moves, by not reading a band's tiles again.
- Skipping from one part of a long movie to another: now that only happens at the end of a part.

## The user has decided
- The license is GPL version 3, as in the other projects.
- No `JOYSTICK.DAT` for other gamepad buttons, which the old version had.

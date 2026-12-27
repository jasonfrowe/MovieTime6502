# .mtv files

Numbers are little-endian. A file is a header of 512 bytes, then the frames, all of the same size.

## Header

| At | Size | |
|---|---|---|
| 0 | 4 | `MTV1` |
| 4 | 1 | Version, 1 |
| 5 | 1 | Columns of cells: the width / 4, up to 80 |
| 6 | 1 | Rows of cells: the height / 4, up to 60 |
| 7 | 1 | Bands, 1-5 |
| 8 | 1 | A frame's size, in sectors of 512 bytes, up to 58 |
| 9 | 1 | Bit 0: the sound has 16 bits, or else 8 unsigned. Bit 1: stereo |
| 10 | 1 | This part of the movie, from 1 |
| 11 | 1 | Parts |
| 12 | 2 | The sound's samples a second |
| 14 | 2 | The sound's bytes in a frame. 0: there's none |
| 16 | 4 | How long a frame is shown, in 65536ths of a vsync (1/60 s) |
| 20 | 4 | Frames in this file |
| 24 | 4 | The frame for the menu's picture |
| 64 | 64 | Title, ending in 0, in code page 437 |
| 128 | 64 | A line about it, the same |

## Frame

| Size | |
|---|---|
| 512 | 256 colors, RGB555 as the VGA has them |
| columns x rows | For each cell, its tile: 0-255, of its band |
| bands x 4096 | Each band's 256 tiles, of 4x4 pixels, a byte for each |
| | The sound that starts with this frame |
| | Zeros, up to the next 512 |

Band *b* begins at row `b * rows / bands`, rounded down.

## Why

- **The VGA decodes it.** This is a mode 2 plane with tiles of 4x4, and each band is a range of scanlines with a configuration of its
  own. The 6502 only changes three addresses a band to show the next frame.
- **Everything is at a multiple of 512**, so the RIA reads a frame straight from the drive to XRAM.
- **Frames have one size**, so seeking is a multiplication, and the speed that's needed is known beforehand.

Measured on 9 pictures of Metropolis at 320x240, against the original (higher is better). "Old" is this project's first format.

| | Bytes | PSNR |
|---|---|---|
| Old, `encode_movie_v4.py` | 18848 | 29.1 dB |
| Old, `encode_movie_v3.py` | 18848 | 30.1 dB |
| 4x4 tiles, 16 colors a band, 2 bands | 8960 | 32.6 dB |
| 8x4 tiles, 16 colors a band, 4 bands | 18912 | 34.0 dB |
| 4x4 tiles, 256 colors a band, 3 bands | 18624 | 36.5 dB |

That was a trial of the formats. The encoder has one palette for all bands. In black and white it has about 200 grays instead of 32, by
making some of red, green and blue a step brighter; that's worth 2.4 dB of the brightness.

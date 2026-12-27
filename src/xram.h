#ifndef XRAM_H
#define XRAM_H

// The map of XRAM. The names XRAM_... are used by CMakeLists.txt too, to load the font.
// Structures and macros of the hardware are from https://picocomputer.github.io/vga.html and ria.html.

#include <rp6502.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "art.h"

#define xreg_vga_canvas(...) xreg(0x1, 0x0, 0x00, __VA_ARGS__)
#define xreg_vga_mode1(...) xreg(0x1, 0x0, 0x01, 1, __VA_ARGS__)
#define xreg_vga_mode2(...) xreg(0x1, 0x0, 0x01, 2, __VA_ARGS__)
#define xreg_vga_mode3(...) xreg(0x1, 0x0, 0x01, 3, __VA_ARGS__)
#define CANVAS_640X480 3
#define CANVAS_640X360 4
#define MODE1_4BPP 0x02
#define MODE1_8X16 0x08
#define MODE2_8BPP 0x03
#define MODE2_HDOUBLE 0x2000
#define MODE2_VDOUBLE 0x4000
#define MODE2_SIZE(width, height) (0x1000 | (((height) / 4 - 1) << 8) | (((width) / 4 - 1) << 4))
#define MODE3_2BPP 0x01

typedef struct {
    bool x_wrap;
    bool y_wrap;
    int16_t x_pos_px;
    int16_t y_pos_px;
    int16_t width_chars;
    int16_t height_chars;
    uint16_t xram_data_ptr;
    uint16_t xram_palette_ptr;
    uint16_t xram_font_ptr;
} mode1_config_t;

typedef struct {
    bool x_wrap;
    bool y_wrap;
    int16_t x_pos_px;
    int16_t y_pos_px;
    int16_t width_tiles;
    int16_t height_tiles;
    uint16_t xram_data_ptr;
    uint16_t xram_palette_ptr;
    uint16_t xram_tile_ptr;
} mode2_config_t;

typedef struct {
    bool x_wrap;
    bool y_wrap;
    int16_t x_pos_px;
    int16_t y_pos_px;
    int16_t width_px;
    int16_t height_px;
    uint16_t xram_data_ptr;
    uint16_t xram_palette_ptr;
} mode3_config_t;

// RGB555, opaque. Each is 0-31.
#define RGB(r, g, b) ((uint16_t)((unsigned)(b) << 11 | (unsigned)(g) << 6 | 0x20 | (r)))

#define COLS 80
#define MAX_BANDS 5
#define MAX_FRAME 29696u // The biggest frame: two fit
#define FRAMES_SIZE 59904u // Two frames of 5 bands with sound, or three of 3

#define MENU_ROWS 30
#define OSD_ROWS 4
#define TITLE_LINES 40
#define TITLE_STRIDE 160 // 640 pixels in 2 bits
#define TITLE_SLICES 10  // Each has a palette of its own, for a gradient
#define BAR_STRIDE 160

// While a movie plays, all of this is frames. In the menu there's only one: the movie's picture.
typedef struct {
    uint8_t poster[MAX_FRAME];
    uint8_t text[MENU_ROWS * COLS * 2];
    uint8_t title[TITLE_LINES * TITLE_STRIDE];
    uint8_t title_font[TITLE_FONT_SIZE];
    uint16_t title_palette[TITLE_SLICES][4];
    mode3_config_t title_config[TITLE_SLICES];
} menu_t;

typedef struct {
    union {
        uint8_t frames[FRAMES_SIZE];
        menu_t menu;
    };
    uint8_t ui_font[4096];
    uint8_t osd[OSD_ROWS * COLS * 2];
    uint8_t bar[BAR_STRIDE];
    uint16_t text_palette[16];
    uint16_t bar_palette[4];
    mode2_config_t band_config[MAX_BANDS];
    mode1_config_t text_config;
    mode3_config_t bar_config;
} xram_t;

#define XRAM(member) ((unsigned)offsetof(xram_t, member))
#define XRAM_UI_FONT XRAM(ui_font)

#define XRAM_GAMEPADS 0xFF78u
#define XRAM_KEYBOARD 0xFFA0u

_Static_assert(2 * MAX_FRAME <= FRAMES_SIZE, "Two frames don't fit");
_Static_assert(sizeof(menu_t) <= FRAMES_SIZE, "The menu is too big");
_Static_assert(sizeof(xram_t) <= XRAM_GAMEPADS, "XRAM is full");

#endif

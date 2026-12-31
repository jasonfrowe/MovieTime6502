#define ART_TABLES
#include "text.h"

#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const uint16_t colors[16] = {
    0, RGB(2, 2, 3), RGB(13, 13, 15), RGB(22, 22, 23), RGB(31, 31, 31), RGB(31, 23, 10), RGB(9, 7, 4), RGB(31, 11, 9),
};

static uint8_t line[COLS * 2];
static uint16_t text_at;

void text_init(void) {
    xram0_write(XRAM(text_palette), colors, sizeof(colors));
}

void text_screen(uint16_t at, uint8_t rows, int16_t y) {
    text_at = at;
    xram0_set(at, 0, rows * (COLS * 2));
    mode1_config_t c = {
        .y_pos_px = y,
        .width_chars = COLS,
        .height_chars = rows,
        .xram_data_ptr = at,
        .xram_palette_ptr = XRAM(text_palette),
        .xram_font_ptr = XRAM(ui_font),
    };
    xram0_write(XRAM(text_config), &c, sizeof(c));
    xreg_vga_mode1(MODE1_4BPP | MODE1_8X16, XRAM(text_config), 1, y, y + rows * 16);
}

void text_begin(uint8_t color, uint8_t back) {
    uint8_t both = back << 4 | color;
    for (uint8_t i = 0; i < COLS * 2; i += 2) {
        line[i] = ' ';
        line[i + 1] = both;
    }
}

void text_char(uint8_t x, uint8_t c, uint8_t color) {
    x *= 2;
    line[x] = c;
    line[x + 1] = (line[x + 1] & 0xF0) | color;
}

void text_put(uint8_t x, const char *s, uint8_t most, uint8_t color) {
    for (; *s && most; ++s, ++x, --most) text_char(x, most == 1 && s[1] ? GLYPH_ELLIPSIS : *s, color);
}

void text_box(uint8_t x, uint8_t n, uint8_t back) {
    for (x *= 2; n; --n, x += 2) {
        line[x] = ' ';
        line[x + 1] = back << 4;
    }
}

void text_right(uint8_t end, const char *s, uint8_t color) {
    text_put(end - strlen(s), s, COLS, color);
}

void text_show(uint8_t row, uint8_t from, uint8_t to) {
    xram0_write(text_at + row * (COLS * 2) + from * 2, line + from * 2, (to - from) * 2);
}

char *put_number(char *to, uint16_t n) {
    char digits[5];
    uint8_t i = 0;
    do digits[i++] = '0' + n % 10;
    while (n /= 10);
    while (i) *to++ = digits[--i];
    *to = '\0';
    return to;
}

static char *two(char *to, uint8_t n) {
    *to++ = '0' + n / 10;
    *to++ = '0' + n % 10;
    return to;
}

char *put_time(char *to, uint32_t seconds) {
    uint16_t minutes = seconds / 60;
    uint8_t s = seconds - minutes * 60ul;
    to = put_number(to, minutes / 60);
    *to++ = ':';
    to = two(to, minutes % 60);
    *to++ = ':';
    to = two(to, s);
    *to = '\0';
    return to;
}

// ---- The title ----

#define TITLE_X 24
#define TITLE_TOP 5
#define TITLE_END 616

static char title[80];
static const char *title_next = "";
static uint16_t title_x;
static bool title_clear;

void title_init(int16_t y) {
    // From the ROM each time, as movies play where it goes
    int font = open("ROM:title_font", O_RDONLY);
    read_xram(XRAM(menu.title_font), TITLE_FONT_SIZE, font);
    close(font);
    xram0_set(XRAM(menu.title), 0, TITLE_LINES * TITLE_STRIDE);
    for (uint8_t i = 0; i < TITLE_SLICES; ++i) {
        // White down to gold. The edges of the letters are see-through, so they're a darker gold.
        uint8_t g = 31 - i, b = 31 - i * 2;
        uint16_t palette[4] = {0, RGB(10, g / 3, b / 4), RGB(21, g * 2 / 3, b / 2), RGB(31, g, b)};
        xram0_write(XRAM(menu.title_palette) + i * sizeof(palette), palette, sizeof(palette));
        mode3_config_t c = {
            .y_pos_px = y,
            .width_px = 640,
            .height_px = TITLE_LINES,
            .xram_data_ptr = XRAM(menu.title),
            .xram_palette_ptr = XRAM(menu.title_palette) + i * sizeof(palette),
        };
        unsigned at = XRAM(menu.title_config) + i * sizeof(c);
        int16_t begin = y + i * (TITLE_LINES / TITLE_SLICES);
        xram0_write(at, &c, sizeof(c));
        xreg_vga_mode3(MODE3_2BPP, at, 2, begin, begin + TITLE_LINES / TITLE_SLICES);
    }
}

static uint16_t title_width(void) {
    uint16_t w = 0;
    for (const char *s = title; *s; ++s) w += title_advance[*s - 32];
    return w;
}

void title_set(const char *s) {
    strncpy(title, s, sizeof(title) - 1);
    for (char *c = title; *c; ++c)
        if (*c < 32 || *c > 126) *c = '?';
    if (title_width() > TITLE_END - TITLE_X) {
        uint8_t n = strlen(title);
        do title[--n] = '\0';
        while (title_width() > TITLE_END - TITLE_X - 3 * 7);
        strcpy(title + n, "...");
    }
    title_next = title;
    title_x = TITLE_X;
    title_clear = true;
}

bool title_draw(void) {
    static uint8_t glyph[6 * TITLE_FONT_LINES];
    if (title_clear) {
        title_clear = false;
        xram0_set(XRAM(menu.title), 0, TITLE_LINES * TITLE_STRIDE);
        return true;
    }
    if (!*title_next) return false;
    uint8_t c = *title_next++ - 32, columns = title_columns[c], shift = (title_x & 3) * 2;
    xram0_read(glyph, XRAM(menu.title_font) + title_at[c], columns * TITLE_FONT_LINES);
    unsigned to = XRAM(menu.title) + TITLE_TOP * TITLE_STRIDE + title_x / 4;
    const uint8_t *from = glyph;
    for (uint8_t y = TITLE_FONT_LINES; y; --y, to += TITLE_STRIDE) {
        // The letters overlap by up to a byte or two, so they're added to what's there
        RIA.addr0 = to;
        RIA.step0 = 1;
        RIA.addr1 = to;
        RIA.step1 = 1;
        uint8_t rest = 0;
        for (uint8_t x = columns; x; --x) {
            uint8_t b = *from++;
            uint8_t v = RIA.rw0 | rest | b >> shift;
            RIA.rw1 = v;
            rest = shift ? b << (8 - shift) : 0;
        }
        if (rest) {
            uint8_t v = RIA.rw0 | rest;
            RIA.rw1 = v;
        }
    }
    title_x += title_advance[c];
    return true;
}

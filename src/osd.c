#include "osd.h"

#include <string.h>

#include "movie.h"
#include "play.h"
#include "text.h"
#include "xram.h"

// Nothing here may ask the RIA for anything, as it may be reading a frame. Writing XRAM is fine.

#define SHOW_FRAMES 240
#define HIDDEN 1000 // A line that isn't on the screen
#define BAR_X 24    // A multiple of 4
#define BAR_CELLS 148 // Bytes, of 4 pixels
#define BAR_LINES 4

static bool shown, numbers;
static uint8_t menu; // The line chosen, or 0
static uint8_t left; // Frames until it goes
static uint8_t dirty; // A bit for each row
static uint8_t filled, wanted; // Of the bar
static int16_t y;
static state_t state;
static uint32_t second;
static uint8_t since;

static void move(bool show) {
    shown = show;
    xram0_poke16(XRAM(text_config) + offsetof(mode1_config_t, y_pos_px), show ? y : HIDDEN);
    xram0_poke8(XRAM(bar_config) + offsetof(mode3_config_t, y_wrap), show);
    xram0_poke16(XRAM(bar_config) + offsetof(mode3_config_t, y_pos_px), show ? 0 : HIDDEN);
}

void osd_init(void) {
    static const uint16_t colors[4] = {0, RGB(8, 8, 9), RGB(31, 23, 10), RGB(31, 31, 31)};
    y = (movie.rows <= 45 ? 360 : 480) - OSD_ROWS * 16;
    text_screen(XRAM(osd), OSD_ROWS, y);
    xram0_write(XRAM(bar_palette), colors, sizeof(colors));
    mode3_config_t c = {
        .width_px = 640,
        .height_px = 1,
        .xram_data_ptr = XRAM(bar),
        .xram_palette_ptr = XRAM(bar_palette),
    };
    xram0_write(XRAM(bar_config), &c, sizeof(c));
    int16_t begin = y + 16 + (16 - BAR_LINES) / 2;
    xreg_vga_mode3(MODE3_2BPP, XRAM(bar_config), 2, begin, begin + BAR_LINES);
    xram0_set(XRAM(bar), 0, BAR_STRIDE);
    xram0_set(XRAM(bar) + BAR_X / 4, 0x55, BAR_CELLS);
    filled = wanted = 0;
    second = 0xFFFFFFFF;
    state = STOPPED;
    left = 0;
    menu = 0;
    since = 255;
    move(false);
}

void osd_wake(void) {
    left = SHOW_FRAMES;
    if (shown) return;
    dirty = 0x0F;
    since = 255;
}

void osd_menu(uint8_t line) {
    menu = line;
    osd_wake();
    dirty |= 8;
}

void osd_numbers(void) {
    numbers = !numbers;
    osd_wake();
    dirty |= 8;
}

void osd_frame(uint8_t frames) {
    if (play.state != state) {
        state = play.state;
        dirty |= 1;
    }
    since = since > 255 - frames ? 255 : since + frames;
    if (state == PAUSED || numbers || menu) left = SHOW_FRAMES;
    else if (left > frames) left -= frames;
    else left = 0;
    if (!left && shown) move(false);
}

static void draw_title(void) {
    static const char glyphs[] = {[STOPPED] = GLYPH_STOP, [LOADING] = GLYPH_TRACK, [PLAYING] = GLYPH_PLAY, [PAUSED] = GLYPH_PAUSE};
    text_begin(PLAIN, PANEL);
    if (state <= PAUSED) text_char(3, glyphs[state], ACCENT);
    text_put(5, movie.title, 56, BRIGHT);
    if (play.mute) text_right(77, "No PCM: update the firmware", WRONG);
}

static void draw_times(void) {
    char s[12];
    text_begin(PLAIN, PANEL);
    put_time(s, second);
    text_put(3, s, 10, BRIGHT);
    put_time(s, movie_seconds(movie.frames));
    text_right(77, s, DIM);
    if (movie.parts > 1) {
        strcpy(s, "Part 1 of 1");
        s[5] = '0' + movie.part;
        s[10] = '0' + movie.parts;
        text_put(34, s, 12, DIM);
    }
}

// For finding out what the drive can do
static void draw_numbers(void) {
    char s[80], *c = s;
    text_begin(DIM, PANEL);
    if (menu) {
        text_put(5, "RESUME", 6, menu == 1 ? BRIGHT : DIM);
        text_put(17, "MOVIE LIST", 10, menu == 2 ? BRIGHT : DIM);
        text_char(menu == 1 ? 3 : 15, GLYPH_PLAY, ACCENT);
        return;
    }
    if (!numbers) {
        text_put(3, "Space: pause   Arrows: 10 s, 1 min   0-9: tenths   I: numbers   Esc: menu", 74, DIM);
        return;
    }
    c = put_number(c, movie_rate());
    strcpy(c, " KB/s  read ");
    c = put_number(c + strlen(c), play.read_ms);
    strcpy(c, " most ");
    c = put_number(c + strlen(c), play.read_most);
    strcpy(c, " of ");
    c = put_number(c + strlen(c), movie.vsyncs / 3932); // ms: 65536ths of a vsync / 65.536 / 60
    strcpy(c, " ms  slots ");
    c = put_number(c + strlen(c), play.slots);
    strcpy(c, "  late ");
    c = put_number(c + strlen(c), play.late);
    strcpy(c, "  gaps ");
    c = put_number(c + strlen(c), play.gaps);
    strcpy(c, "  drift ");
    c += strlen(c);
    if (play.off < 0) *c++ = '-';
    put_number(c, play.off < 0 ? -play.off : play.off);
    text_put(3, s, 74, play.late || play.gaps ? ACCENT : PLAIN);
}

void osd_draw(void) {
    if (!left) return;
    if (dirty & 1) {
        dirty &= ~1;
        draw_title();
        text_show(0, 0, COLS);
        return;
    }
    if (dirty & 2) {
        dirty &= ~2;
        text_begin(PLAIN, PANEL);
        text_show(1, 0, COLS);
        return;
    }
    if (dirty & 4) {
        dirty &= ~4;
        draw_times();
        text_show(2, 0, COLS);
        return;
    }
    if (dirty & 8) {
        dirty &= ~8;
        draw_numbers();
        text_show(3, 0, COLS);
        return;
    }
    if (filled != wanted) {
        // The end of the bar is brighter
        uint8_t from = filled < wanted ? filled : wanted, to = filled < wanted ? wanted : filled;
        RIA.addr0 = XRAM(bar) + BAR_X / 4 + from;
        RIA.step0 = 1;
        for (uint8_t i = from; i <= to && i < BAR_CELLS; ++i) RIA.rw0 = i < wanted ? 0xAA : i == wanted ? 0xFF : 0x55;
        filled = wanted;
        return;
    }
    if (!shown) {
        move(true);
        return;
    }
    if (since < 10) return;
    since = 0;
    uint32_t now = movie_seconds(play.frame);
    if (now != second) {
        second = now;
        dirty |= numbers ? 4 | 8 : 4;
    }
    wanted = play.frame * BAR_CELLS / movie.frames;
}

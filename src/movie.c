#include "movie.h"

#include <fcntl.h>
#include <rp6502.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "xram.h"

#define PALETTE 512
#define TILES 4096 // Bytes for a band

movie_t movie;
uint16_t frame_size;
static uint16_t tiles_at; // in a frame
static uint16_t map_at[MAX_BANDS];

static uint8_t band_row(uint8_t band) {
    return (uint16_t)band * movie.rows / movie.bands;
}

int movie_open(const char *path) {
    int file = open(path, O_RDONLY);
    if (file < 0) return -1;
    if (read(file, &movie, sizeof(movie)) == sizeof(movie) && memcmp(movie.magic, "MTV1", 4) == 0 && movie.version == 1 &&
        movie.bands >= 1 && movie.bands <= MAX_BANDS && movie.cols && movie.cols <= 80 && movie.rows >= movie.bands &&
        movie.rows <= 60 && movie.frames && movie.vsyncs >= 0x10000 && movie.sectors <= MAX_FRAME / SECTOR) {
        frame_size = movie.sectors * SECTOR;
        tiles_at = PALETTE + (uint16_t)movie.cols * movie.rows;
        for (uint8_t b = 0; b < movie.bands; ++b) map_at[b] = PALETTE + band_row(b) * (uint16_t)movie.cols;
        movie.title[63] = movie.about[63] = '\0';
        if (tiles_at + (uint32_t)movie.bands * TILES + movie.sound <= frame_size) return file;
    }
    close(file);
    return -1;
}

bool movie_to_frame(int file, uint32_t frame) {
    return lseek(file, SECTOR + frame * frame_size, SEEK_SET) >= 0;
}

bool movie_screen(bool full) {
    bool wide = full && movie.rows <= 45;
    int16_t height = wide ? 360 : 480;
    if (full) xreg_vga_canvas(wide ? CANVAS_640X360 : CANVAS_640X480);
    int16_t y = (height - movie.rows * 8) / 2;
    for (uint8_t b = 0; b < movie.bands; ++b) {
        uint8_t rows = band_row(b + 1) - band_row(b);
        mode2_config_t c = {
            .x_pos_px = (640 - movie.cols * 8) / 2,
            .y_pos_px = y,
            .width_tiles = movie.cols,
            .height_tiles = rows,
        };
        unsigned at = XRAM(band_config) + b * sizeof(c);
        xram0_write(at, &c, sizeof(c));
        // Tiles of 4x4 came with firmware 0.44
        if (xreg_vga_mode2(MODE2_8BPP | MODE2_SIZE(4, 4) | MODE2_HDOUBLE | MODE2_VDOUBLE, at, 0, y, y + rows * 8) < 0) return false;
        y += rows * 8;
    }
    return true;
}

void movie_show(uint16_t at) {
    unsigned config = XRAM(band_config) + offsetof(mode2_config_t, xram_data_ptr);
    uint16_t tiles = at + tiles_at;
    for (uint8_t b = 0; b < movie.bands; ++b) {
        uint16_t map = at + map_at[b];
        RIA.addr0 = config;
        RIA.step0 = 1;
        RIA.rw0 = map & 0xFF;
        RIA.rw0 = map >> 8;
        RIA.rw0 = at & 0xFF;
        RIA.rw0 = at >> 8;
        RIA.rw0 = tiles & 0xFF;
        RIA.rw0 = tiles >> 8;
        config += sizeof(mode2_config_t);
        tiles += TILES;
    }
}

void movie_dim(uint16_t *colors) {
    for (uint16_t i = 0; i < 256; ++i) colors[i] = (colors[i] >> 1 & 0x7BCF) | 0x20;
}

uint32_t movie_seconds(uint32_t frame) {
    return frame * (movie.vsyncs >> 8) / (60 * 256u);
}

uint16_t movie_frames(uint16_t seconds) {
    return (seconds * (60 * 256ul) + (movie.vsyncs >> 9)) / (movie.vsyncs >> 8);
}

uint16_t movie_rate(void) {
    return movie.sectors * (60 * 128ul) / (movie.vsyncs >> 8);
}

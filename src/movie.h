#ifndef MOVIE_H
#define MOVIE_H

#include <stdbool.h>
#include <stdint.h>

#define SECTOR 512

// The start of a file, as tools/movietime.py writes it. See docs/format.md
typedef struct {
    char magic[4];
    uint8_t version;
    uint8_t cols, rows; // Cells of 4x4 pixels
    uint8_t bands;
    uint8_t sectors; // of a frame
    uint8_t flags;
    uint8_t part, parts;
    uint16_t rate;   // The sound's samples a second
    uint16_t sound;  // and its bytes in a frame
    uint32_t vsyncs; // A frame's length, in 65536ths of a vsync
    uint32_t frames;
    uint32_t poster;
    uint8_t unused[36];
    char title[64], about[64];
} movie_t;
_Static_assert(sizeof(movie_t) == 192, "As in the file");

#define FLAG_16_BITS 1
#define FLAG_STEREO 2

extern movie_t movie; // The last one opened
extern uint16_t frame_size;

int movie_open(const char *path);               // The file, or -1 if it isn't a movie
bool movie_to_frame(int file, uint32_t frame);  // Where the next read is
bool movie_screen(bool full);                   // Programs the VGA for its size. false if the firmware can't. full: with nothing else, or else behind the menu
void movie_show(uint16_t at);                   // The frame at this address of XRAM
void movie_dim(uint16_t *colors);               // 256 of them, to half as bright
uint32_t movie_seconds(uint32_t frame);
uint16_t movie_frames(uint16_t seconds);        // at most 300
uint16_t movie_rate(void);                      // KB a second

#endif

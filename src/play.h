#ifndef PLAY_H
#define PLAY_H

#include <stdbool.h>
#include <stdint.h>

typedef enum { STOPPED, LOADING, PLAYING, PAUSED, ENDED, FAILED } state_t;

typedef struct {
    state_t state;
    uint32_t frame;     // On the screen
    uint8_t slots;      // Frames that fit in XRAM
    bool mute;          // It has sound, but there's no PCM: device
    uint16_t late;      // Frames that weren't there in time
    uint16_t gaps;      // Times the sound ran out
    uint16_t read_ms;   // How long reading a frame takes: the last one
    uint16_t read_most; // and the longest
    int16_t off;        // How far the picture is behind the sound, in 256ths of a vsync
} play_t;

extern play_t play;

bool play_start(const char *path);
void play_poll(void);              // As often as possible
void play_vsync(uint8_t n);        // Right after each vsync
void play_hold(bool hold); // Pause, or go on
void play_pause(void);
void play_skip(int16_t seconds);
void play_tenth(uint8_t n);        // 0 is the start
void play_stop(void);

#endif

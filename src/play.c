#include "play.h"

#include <fcntl.h>
#include <rp6502.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "folder.h"
#include "movie.h"
#include "text.h"
#include "xram.h"

// XRAM is a ring of slots, with a frame and its sound in each. The RIA reads a frame from the drive into the next
// free slot by itself; meanwhile RIA.busy is set, and nothing may be asked of the RIA. In between, the sound goes
// from the slots to the PCM: device, which holds 4096 bytes.
//
// The clock is the vsync. The sound has its own, so the picture is moved a bit whenever they drift apart.

#define ATTR_PCM_UNDERRUNS 0x0E
#define ATTR_CLK_RUN_MS 0x10
#define MAX_SLOTS 5

play_t play;
volatile uint8_t test_read_ms; // The tests set this, for a drive that's as slow

static char path[MAX_PATH];
static int file = -1, pcm = -1;
static uint16_t slot_at[MAX_SLOTS];
static uint16_t sound_at; // in a frame

static bool reading;
static uint16_t read_since;
static uint32_t loaded;  // The next frame to read
static uint8_t load_slot;
static uint8_t ahead;    // Loaded, not shown yet
static uint8_t show_slot;

static uint8_t unheard;  // Loaded, their sound not yet all sent
static uint8_t sound_slot;
static uint16_t sent;    // Of the first of those
static bool try_sound;

static int32_t left;     // Until the next frame, in 65536ths of a vsync
static bool resume;      // After loading, play
static bool measure;
static bool starved;     // Waiting for a frame that's late
static int16_t drift;

static bool seeking;
static uint32_t seek_to;

static uint16_t now_ms(void) {
    return (uint16_t)ria_attr_get(ATTR_CLK_RUN_MS);
}

static uint8_t after(uint8_t slot) {
    return slot + 1 == play.slots ? 0 : slot + 1;
}

// ---- Reading ----

static void start_reading(void) {
    uint16_t at = slot_at[load_slot];
    read_since = now_ms();
    RIA.xstack = at >> 8;
    RIA.xstack = at & 0xFF;
    RIA.xstack = frame_size >> 8;
    RIA.xstack = frame_size & 0xFF;
    RIA.a = file;
    RIA.op = RIA_OP_READ_XRAM;
    reading = true;
}

static void end_reading(void) {
    // First of all, as the next call replaces it
    unsigned got = ria_spin();
    while (test_read_ms && (uint16_t)(now_ms() - read_since) < test_read_ms) {
    }
    reading = false;
    if (got != frame_size) {
        play.state = FAILED;
        return;
    }
    if (seeking) return;
    play.read_ms = now_ms() - read_since;
    if (play.read_ms > play.read_most) play.read_most = play.read_ms;
    load_slot = after(load_slot);
    ++loaded;
    ++ahead;
    ++unheard;
    try_sound = true;
}

static bool room(void) {
    uint8_t used = ahead + 1; // and the one on the screen
    if (pcm >= 0 && unheard > used) used = unheard;
    return used < play.slots && loaded < movie.frames;
}

static void seek(void) {
    seeking = false;
    if (pcm >= 0) lseek(pcm, 0, SEEK_SET); // Quiet
    if (!movie_to_frame(file, seek_to)) {
        play.state = FAILED;
        return;
    }
    loaded = seek_to;
    load_slot = sound_slot = after(show_slot);
    ahead = unheard = 0;
    sent = 0;
    drift = 0;
    play.state = LOADING;
}

// ---- Sound ----

static void send_sound(void) {
    try_sound = false;
    while (unheard) {
        if (pcm >= 0) {
            int n = write_xram(slot_at[sound_slot] + sound_at + sent, movie.sound - sent, pcm);
            if (n <= 0) return;
            sent += n;
            if (sent < movie.sound) return; // The buffer's full
        }
        sent = 0;
        sound_slot = after(sound_slot);
        --unheard;
    }
}

// Where the sound is, against the picture. One look is as coarse as a vsync, so it's an average.
static void compare(void) {
    measure = false;
    if (pcm < 0 || play.state != PLAYING) return;
    int32_t bytes = (int32_t)(ahead + 1 - unheard) * movie.sound + sent - lseek(pcm, 0, SEEK_CUR);
    int16_t length = movie.vsyncs >> 8;
    int16_t sound = bytes * length / (int32_t)movie.sound;
    int16_t picture = length - (int16_t)(left >> 8);
    drift += (sound - picture - drift) / 8;
    play.off = drift;
    if (drift > 192 || drift < -192) {
        left -= (int32_t)(drift / 2) << 8;
        drift /= 2;
    }
    uint16_t gaps = ria_attr_get(ATTR_PCM_UNDERRUNS);
    if (loaded < movie.frames) play.gaps += gaps;
}

// ---- Pictures ----

static void show(void) {
    show_slot = after(show_slot);
    movie_show(slot_at[show_slot]);
    --ahead;
    play.frame = loaded - ahead - 1;
    measure = true;
    starved = false;
}

void play_vsync(uint8_t n) {
    try_sound = true;
    if (play.state == LOADING) {
        if (reading || seeking || !ahead) return;
        if (resume && room()) return;
        show();
        left = movie.vsyncs;
        play.state = resume ? PLAYING : PAUSED;
        return;
    }
    if (play.state != PLAYING || seeking) return;
    left -= (int32_t)n << 16;
    if (left > 0x7FFF) return; // Nearer to the next vsync
    if (ahead) {
        if (left < -0x10000 && !starved) ++play.late;
        show();
        left += movie.vsyncs;
        if (left < 0x8000 && ahead) { // Too late already: on to the next
            show();
            left += movie.vsyncs;
            ++play.late;
        }
        if (left < 0) left = 0;
    } else if (loaded == movie.frames && !reading) {
        if (left < -(int32_t)movie.vsyncs) play.state = ENDED;
    } else {
        // It isn't there yet. The clock waits.
        if (!starved) ++play.late;
        starved = true;
        left = -0x10000;
    }
}

// ---- The movie ----

static bool open_movie(void) {
    file = movie_open(path);
    if (file < 0) return false;
    play.slots = FRAMES_SIZE / frame_size;
    if (play.slots > MAX_SLOTS) play.slots = MAX_SLOTS;
    uint16_t at = 0;
    for (uint8_t i = 0; i < play.slots; ++i, at += frame_size) slot_at[i] = at;
    sound_at = 512 + (uint16_t)movie.cols * movie.rows + movie.bands * 4096u;
    play.mute = false;
    if (movie.sound) {
        char name[20], *c;
        strcpy(name, "PCM:");
        c = put_number(name + 4, movie.rate);
        strcpy(c, movie.flags & FLAG_16_BITS ? ",16," : ",8,");
        strcat(c, movie.flags & FLAG_STEREO ? "2" : "1");
        pcm = open(name, O_WRONLY);
        play.mute = pcm < 0;
    }
    seek_to = 0;
    seeking = resume = true;
    show_slot = 0;
    play.state = LOADING;
    return true;
}

static void close_movie(void) {
    if (reading) ria_spin(); // Waits for it
    reading = false;
    if (pcm >= 0) {
        lseek(pcm, 0, SEEK_SET);
        close(pcm);
    }
    if (file >= 0) close(file);
    file = pcm = -1;
}

bool play_start(const char *name) {
    play_stop();
    memset(&play, 0, sizeof(play));
    strcpy(path, name);
    if (!open_movie()) return false;
    xram0_set(0, 0, 0x7FFF); // No bits of the menu before the first frame
    xram0_set(0x7FFF, 0, FRAMES_SIZE - 0x7FFF);
    if (movie_screen(true)) return true;
    play_stop();
    return false;
}

// A long movie is in several files: NAME.mtv, NAME.2.mtv and so on
static bool next_part(void) {
    if (movie.part >= movie.parts || movie.part > 8) return false;
    char *end = path + strlen(path) - 4; // ".mtv"
    uint8_t part = movie.part + 1;
    if (movie.part > 1) end -= 2;
    if (end + 7 > path + MAX_PATH) return false;
    end[0] = '.';
    end[1] = '0' + part;
    strcpy(end + 2, ".mtv");
    close_movie();
    return open_movie();
}

void play_poll(void) {
    if (reading) {
        if (RIA.busy & 0x80) return;
        end_reading();
        return;
    }
    if (play.state == ENDED && next_part()) return;
    if (play.state != LOADING && play.state != PLAYING && play.state != PAUSED) return;
    if (seeking) {
        seek();
        return;
    }
    if (try_sound && play.state == PLAYING) send_sound();
    if (measure) compare();
    if (room()) start_reading();
}

void play_pause(void) {
    if (play.state == PLAYING) {
        // The buffer is emptied, and the sound of the frame on the screen begins again later. It's still in its slot.
        play.state = PAUSED;
        resume = false;
        seek_to = play.frame;
        seeking = true;
    } else if (play.state == PAUSED) {
        resume = true;
        play.state = LOADING;
    } else if (play.state == LOADING) {
        resume = !resume;
    }
}

void play_hold(bool hold) {
    if (play.state == LOADING) resume = !hold;
    else if (play.state == (hold ? PLAYING : PAUSED)) play_pause();
}

static void go(uint32_t frame) {
    if (play.state != PLAYING && play.state != PAUSED && play.state != LOADING) return;
    if (play.state == PLAYING) resume = true;
    seek_to = frame < movie.frames ? frame : movie.frames - 1;
    seeking = true;
}

void play_skip(int16_t seconds) {
    uint32_t from = seeking || play.state == LOADING ? seek_to : play.frame;
    uint16_t n = movie_frames(abs(seconds));
    if (seconds > 0) go(from + n);
    else go(from > n ? from - n : 0);
}

void play_tenth(uint8_t n) {
    go(movie.frames / 10 * n);
}

void play_stop(void) {
    close_movie();
    seeking = false;
    play.state = STOPPED;
}

#include "input.h"

#include <string.h>

#include "hidkeys.h"
#include "xram.h"

#define PADS 4
#define PAD_SIZE 10
#define PAD_CONNECTED 0x80

#define KEY(k) ((k) >> 3), (1 << ((k) & 7))
#define PAD(field, mask) (32 + (field)), (mask) // After the keyboard's 32 bytes

// Repeats, in frames: how long until the first one; and until the next
#define DELAY 24

typedef struct {
    uint8_t byte, mask;
    uint8_t action;
    uint8_t repeat; // 0: it doesn't
} control_t;

static const control_t controls[] = {
    {KEY(HID_KEY_ESCAPE), ACTION_BACK, 0},
    {KEY(HID_KEY_BACKSPACE), ACTION_BACK, 0},
    {KEY(HID_KEY_Q), ACTION_QUIT, 0},
    {KEY(HID_KEY_ARROW_UP), ACTION_UP, 4},
    {KEY(HID_KEY_ARROW_DOWN), ACTION_DOWN, 4},
    {KEY(HID_KEY_ARROW_LEFT), ACTION_LEFT, 8},
    {KEY(HID_KEY_ARROW_RIGHT), ACTION_RIGHT, 8},
    {KEY(HID_KEY_PAGE_UP), ACTION_PAGE_UP, 8},
    {KEY(HID_KEY_PAGE_DOWN), ACTION_PAGE_DOWN, 8},
    {KEY(HID_KEY_HOME), ACTION_FIRST, 0},
    {KEY(HID_KEY_END), ACTION_LAST, 0},
    {KEY(HID_KEY_ENTER), ACTION_OK, 0},
    {KEY(HID_KEY_SPACE), ACTION_PAUSE, 0},
    {KEY(HID_KEY_I), ACTION_NUMBERS, 0},
    {KEY(HID_KEY_0), ACTION_0, 0},
    {KEY(HID_KEY_1), ACTION_0 + 1, 0},
    {KEY(HID_KEY_2), ACTION_0 + 2, 0},
    {KEY(HID_KEY_3), ACTION_0 + 3, 0},
    {KEY(HID_KEY_4), ACTION_0 + 4, 0},
    {KEY(HID_KEY_5), ACTION_0 + 5, 0},
    {KEY(HID_KEY_6), ACTION_0 + 6, 0},
    {KEY(HID_KEY_7), ACTION_0 + 7, 0},
    {KEY(HID_KEY_8), ACTION_0 + 8, 0},
    {KEY(HID_KEY_9), ACTION_0 + 9, 0},
    {PAD(0, 0x01), ACTION_UP, 4},
    {PAD(0, 0x02), ACTION_DOWN, 4},
    {PAD(0, 0x04), ACTION_LEFT, 8},
    {PAD(0, 0x08), ACTION_RIGHT, 8},
    {PAD(2, 0x01), ACTION_OK, 0}, // A
    {PAD(2, 0x02), ACTION_BACK, 0}, // B
    {PAD(2, 0x10), ACTION_NUMBERS, 0}, // Y
    {PAD(2, 0x40), ACTION_PAGE_UP, 8}, // L1
    {PAD(2, 0x80), ACTION_PAGE_DOWN, 8}, // R1
    {PAD(3, 0x04), ACTION_BACK, 0}, // Select
    {PAD(3, 0x08), ACTION_PAUSE, 0}, // Start
    {PAD(3, 0x10), ACTION_QUIT, 0}, // Home
};
#define CONTROLS (sizeof(controls) / sizeof(controls[0]))

static uint8_t now[36], before[36]; // The keyboard, and the first gamepad's buttons
static const control_t *held;       // The last one pressed
static uint8_t held_action, held_for;

static void read(void) {
    xram0_read(now, XRAM_KEYBOARD, 32);
    memset(now + 32, 0, 4);
    for (uint8_t p = 0; p < PADS; ++p) {
        xram0_read(now + 32, XRAM_GAMEPADS + p * PAD_SIZE, 4);
        if (now[32] & PAD_CONNECTED) return;
    }
    memset(now + 32, 0, 4);
}

void input_init(void) {
    xram0_set(XRAM_KEYBOARD, 0, 32);
    xram0_set(XRAM_GAMEPADS, 0, PADS * PAD_SIZE);
    xreg(0, 0, 0x00, XRAM_KEYBOARD);
    xreg(0, 0, 0x02, XRAM_GAMEPADS);
    memset(before, 0xFF, sizeof(before)); // The Enter that started the program isn't for us
}

action_t input_read(uint8_t frames) {
    action_t action = ACTION_NONE;
    read();
    const control_t *c = controls;
    for (uint8_t i = CONTROLS; i; --i, ++c) {
        if (now[c->byte] & ~before[c->byte] & c->mask) {
            held = c;
            held_for = 0;
            action = held_action = c->action;
            break;
        }
    }
    if (!action && held) {
        if (!(now[held->byte] & held->mask) || !held->repeat) {
            held = 0;
        } else {
            held_for += frames;
            if (held_for >= DELAY) {
                held_for = DELAY - held->repeat;
                action = held_action;
            }
        }
    }
    memcpy(before, now, sizeof(before));
    return action;
}

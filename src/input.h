#ifndef INPUT_H
#define INPUT_H

#include <stdint.h>

typedef enum {
    ACTION_NONE,
    ACTION_UP,
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_PAGE_UP,
    ACTION_PAGE_DOWN,
    ACTION_FIRST,
    ACTION_LAST,
    ACTION_OK,
    ACTION_PAUSE,
    ACTION_BACK,
    ACTION_NUMBERS, // About the drive and the sound
    ACTION_MENU,
    ACTION_QUIT,
    ACTION_0,       // to 9
} action_t;

void input_init(void);
action_t input_read(uint8_t frames); // Once a frame. A held key repeats, where that makes sense

#endif

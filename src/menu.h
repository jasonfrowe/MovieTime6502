#ifndef MENU_H
#define MENU_H

#include <stdbool.h>
#include <stdint.h>

#include "input.h"

void menu_screen(void);            // Programs the VGA for the menu
void menu_folder(const char *at);  // The list has changed; the cursor goes to this name, or to the start
void menu_say(const char *s, bool wrong);
action_t menu_box(action_t action); // Gives the box with QUIT its keys. Returns what's left to do
void menu_browse(action_t action);
uint16_t menu_cursor(void);
void menu_frame(uint8_t frames);
bool menu_draw(void);              // One piece. false if there was nothing to do

#endif

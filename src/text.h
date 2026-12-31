#ifndef TEXT_H
#define TEXT_H

#include <stdint.h>

#include "xram.h"

enum { CLEAR, PANEL, DIM, PLAIN, BRIGHT, ACCENT, CURSOR, WRONG }; // Colors. CLEAR shows the movie

void text_init(void);
void text_screen(uint16_t at, uint8_t rows, int16_t y); // Where text goes, and programs the VGA for it. All clear

// A row is put together in RAM, then shown at once
void text_begin(uint8_t color, uint8_t back);
void text_put(uint8_t x, const char *s, uint8_t most, uint8_t color); // With an ellipsis if it's longer
void text_char(uint8_t x, uint8_t c, uint8_t color);
void text_box(uint8_t x, uint8_t n, uint8_t back);                    // Blank, in another color
void text_right(uint8_t end, const char *s, uint8_t color); // Its last character is before end
void text_show(uint8_t row, uint8_t from, uint8_t to);      // to: one past the last column

char *put_number(char *to, uint16_t n);                     // Return the end
char *put_time(char *to, uint32_t seconds);

// The big title, in the menu
void title_init(int16_t y);
void title_set(const char *s);
bool title_draw(void); // A letter. false if there was nothing to do

#endif

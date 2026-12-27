#ifndef OSD_H
#define OSD_H

#include <stdbool.h>
#include <stdint.h>

// What's shown over the movie: its title, the time, and a bar

void osd_init(void); // After movie_screen()
void osd_wake(void); // Show it for some seconds
void osd_numbers(void);
void osd_frame(uint8_t frames);
void osd_draw(void); // One piece, if there's something to draw

#endif

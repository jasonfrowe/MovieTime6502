#include "menu.h"

#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#include "folder.h"
#include "movie.h"
#include "text.h"
#include "xram.h"

// The picture of the movie at the cursor fills the screen, half as bright. Over it are a big title and the list.

#define TITLE_Y 40
#define ROW_ABOUT 6
#define ROW_LIST 9
#define LIST_ROWS 18
#define ROW_FOOT 28
#define LIST_X 2
#define LIST_END 78
#define REST 12 // Frames that the cursor rests before the picture is read

static uint16_t cursor, top;
static uint32_t rows; // A bit for each row of the list to draw
static bool head, about, foot;
static uint8_t rest;
static bool look;     // For the movie at the cursor
static bool found;    // movie is the one at the cursor
static const char *said = "";
static bool said_wrong;

static void moved(void);

// The box over the list, with QUIT
#define BOX_ROW 6
#define BOX_X 27
#define BOX_WIDTH 26
#define BOX_LINES 2
static uint8_t box; // 0: it's closed; else the line, from 1

#define ALL_ROWS ((1ul << LIST_ROWS) - 1)

void menu_screen(void) {
    memset(&movie, 0, sizeof(movie));
    xreg_vga_canvas(CANVAS_640X480);
    text_screen(XRAM(menu.text), MENU_ROWS, 0);
    title_init(TITLE_Y);
    head = foot = true;
    rows = ALL_ROWS;
    rest = 0;
    moved();
}

static void name_of(uint16_t i, char *to) {
    strcpy(to, folder_name(i));
    if (folder_type(i) != ENTRY_MOVIE) return;
    to[strlen(to) - 4] = '\0';
    for (char *c = to; *c; ++c)
        if (*c == '_') *c = ' ';
}

static void moved(void) {
    static char name[MAX_NAME + 1];
    rest = 0;
    look = folder_count && folder_type(cursor) == ENTRY_MOVIE;
    found = false;
    about = true;
    if (look) name_of(cursor, name);
    else strcpy(name, "MovieTime");
    title_set(name);
}

void menu_folder(const char *at) {
    int16_t i = at ? folder_find(at) : -1;
    if (i < 0) i = folder_count > 1 && folder_type(0) == ENTRY_UP; // Not on ".."
    cursor = i;
    top = cursor >= LIST_ROWS ? cursor - LIST_ROWS / 2 : 0;
    menu_say(folder_full ? "Too many files: these aren't all" : "", folder_full);
    head = true;
    rows = ALL_ROWS;
    moved();
}

void menu_say(const char *s, bool wrong) {
    said = s;
    said_wrong = wrong;
    foot = true;
}

action_t menu_box(action_t action) {
    action_t does = ACTION_NONE;
    if (!box) {
        if (action != ACTION_MENU) return action;
        box = 1;
    } else if (action == ACTION_UP || action == ACTION_DOWN) {
        box = BOX_LINES + 1 - box;
    } else if (action == ACTION_OK || action == ACTION_PAUSE) {
        if (box == BOX_LINES) does = ACTION_QUIT;
        box = 0;
    } else if (action == ACTION_MENU || action == ACTION_BACK) {
        box = 0;
    } else {
        return action == ACTION_QUIT ? action : ACTION_NONE;
    }
    rows |= ((1ul << (BOX_LINES + 2)) - 1) << BOX_ROW;
    return does;
}

void menu_browse(action_t action) {
    if (!folder_count) return;
    uint16_t last = folder_count - 1, to = cursor;
    switch (action) {
    case ACTION_UP: to = cursor ? cursor - 1 : 0; break;
    case ACTION_DOWN: to = cursor + 1; break;
    case ACTION_PAGE_UP:
    case ACTION_LEFT: to = cursor > LIST_ROWS ? cursor - LIST_ROWS : 0; break;
    case ACTION_PAGE_DOWN:
    case ACTION_RIGHT: to = cursor + LIST_ROWS; break;
    case ACTION_FIRST: to = 0; break;
    case ACTION_LAST: to = last; break;
    default: return;
    }
    if (to > last) to = last;
    if (to == cursor) return;
    uint16_t old = top;
    rows |= 1ul << (cursor - top);
    cursor = to;
    if (cursor < top) top = cursor;
    if (cursor >= top + LIST_ROWS) top = cursor - (LIST_ROWS - 1);
    if (top != old) rows = ALL_ROWS;
    else rows |= 1ul << (cursor - top);
    if (said[0]) menu_say("", false);
    moved();
}

uint16_t menu_cursor(void) {
    return cursor;
}

void menu_frame(uint8_t frames) {
    if (rest < REST) rest += frames;
}

static void read_picture(void) {
    static char path[MAX_PATH];
    look = false;
    int file = path_join(path, folder_path, folder_name(cursor)) ? movie_open(path) : -1;
    about = true;
    if (file < 0) {
        menu_say("This isn't a movie for MovieTime: make it with tools/movietime.py", true);
        memset(&movie, 0, sizeof(movie));
        return;
    }
    found = true;
    if (movie.title[0]) title_set(movie.title);
    // Black while the picture changes: its colors come last
    static uint8_t colors[512];
    xram0_set(XRAM(menu.poster), 0, sizeof(colors));
    unsigned rest_of_it = frame_size - sizeof(colors);
    if (movie_to_frame(file, movie.poster) && read(file, colors, sizeof(colors)) == sizeof(colors) &&
        (unsigned)read_xram(XRAM(menu.poster) + sizeof(colors), rest_of_it, file) == rest_of_it) {
        movie_screen(false);
        movie_show(XRAM(menu.poster));
        movie_dim((uint16_t *)colors);
        xram0_write(XRAM(menu.poster), colors, sizeof(colors));
    }
    close(file);
}

static void draw_row(uint8_t r) {
    static char name[MAX_NAME + 1];
    uint16_t i = top + r;
    bool at = i == cursor;
    if (i >= folder_count) {
        text_begin(PLAIN, CLEAR);
    } else {
        entry_t type = folder_type(i);
        text_begin(PLAIN, at ? CURSOR : CLEAR);
        text_char(LIST_X + 1, type == ENTRY_UP ? GLYPH_UP : type == ENTRY_FOLDER ? GLYPH_FOLDER : GLYPH_PLAY, at ? ACCENT : PLAIN);
        name_of(i, name);
        text_put(LIST_X + 3, name, LIST_END - LIST_X - 6, at ? BRIGHT : PLAIN);
    }
    if (folder_count > LIST_ROWS) {
        uint8_t thumb = (uint32_t)top * (LIST_ROWS - 3) / (folder_count - LIST_ROWS);
        if (r >= thumb && r < thumb + 3) text_char(LIST_END - 1, GLYPH_THUMB, ACCENT);
    }
    if (box && r >= BOX_ROW && r < BOX_ROW + BOX_LINES + 2) {
        static const char *const lines[BOX_LINES] = {"RESUME", "QUIT"};
        uint8_t n = r - BOX_ROW; // The first and the last are margins
        text_box(BOX_X, BOX_WIDTH, n == box ? CURSOR : PANEL);
        if (n == box) text_char(BOX_X + 2, GLYPH_PLAY, ACCENT);
        if (n && n <= BOX_LINES) text_put(BOX_X + 4, lines[n - 1], 20, n == box ? BRIGHT : PLAIN);
    }
    text_show(ROW_LIST + r, LIST_X, LIST_END);
}

static void draw_about(void) {
    char s[24], *c;
    text_begin(PLAIN, CLEAR);
    if (found) {
        uint8_t x = 3;
        c = put_time(s, movie_seconds(movie.frames));
        text_put(x, s, 20, ACCENT);
        x += c - s + 3;
        if (movie.parts > 1) {
            strcpy(s, "1st of 1 parts");
            s[7] = '0' + movie.parts;
            text_put(x, s, 20, PLAIN);
            x += 17;
        }
        c = put_number(s, movie_rate());
        strcpy(c, " KB/s");
        text_put(x, s, 20, PLAIN);
        x += c + 5 - s + 3;
        if (!movie.sound) {
            text_put(x, "silent", 6, PLAIN);
            x += 9;
        }
        text_put(x, movie.about, 77 - x, PLAIN);
    }
    text_show(ROW_ABOUT, 0, COLS);
}

bool menu_draw(void) {
    if (rows) {
        for (uint8_t r = 0; r < LIST_ROWS; ++r) {
            if (rows & 1ul << r) {
                rows &= ~(1ul << r);
                draw_row(r);
                return true;
            }
        }
    }
    if (title_draw()) return true;
    if (about) {
        about = false;
        draw_about();
        return true;
    }
    if (head) {
        head = false;
        text_begin(PLAIN, CLEAR);
        text_put(3, folder_path, 60, PLAIN);
        text_right(77, "MovieTime", ACCENT);
        text_show(1, 0, COLS);
        return true;
    }
    if (foot) {
        foot = false;
        text_begin(DIM, CLEAR);
        if (said[0]) text_put(3, said, 74, said_wrong ? WRONG : BRIGHT);
        else if (!folder_count) text_put(3, "No movies here. Make some with tools/movietime.py", 74, PLAIN);
        else text_put(3, "Enter: play   Arrows: choose   Backspace: folder above   Q: quit", 74, PLAIN);
        text_show(ROW_FOOT, 0, COLS);
        return true;
    }
    if (look && rest >= REST) {
        read_picture();
        return true;
    }
    return false;
}

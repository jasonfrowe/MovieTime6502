#include <rp6502.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <unistd.h>

#include "folder.h"
#include "input.h"
#include "menu.h"
#include "osd.h"
#include "play.h"
#include "text.h"

// Without malloc(), which takes 4 KB. The RIA has no more arguments than this.
void *__argv_mem(size_t size) {
    static char memory[512];
    return size <= sizeof(memory) ? memory : NULL;
}

static uint8_t vsync;
static bool quit;

static uint8_t frames(void) {
    uint8_t n = RIA.vsync - vsync;
    vsync += n;
    return n;
}

// ---- A movie ----

static uint8_t menu; // The line chosen: RESUME or MOVIE LIST. 0: it's closed

// The menu holds the movie. Returns false to leave it
static bool act_menu(action_t action) {
    switch (action) {
    case ACTION_UP:
    case ACTION_DOWN:
    case ACTION_LEFT:
    case ACTION_RIGHT: menu = 3 - menu; break;
    case ACTION_OK:
        if (menu == 2) return false;
    case ACTION_MENU: // It goes on, whatever is chosen
    case ACTION_BACK:
    case ACTION_PAUSE:
        menu = 0;
        play_hold(false);
        break;
    case ACTION_QUIT: quit = true; return false;
    default: return true;
    }
    osd_menu(menu);
    return true;
}

static bool act(action_t action) {
    if (menu) return act_menu(action);
    if (action >= ACTION_0) {
        play_tenth(action - ACTION_0);
        osd_wake();
        return true;
    }
    switch (action) {
    case ACTION_NONE: return true;
    case ACTION_OK:
    case ACTION_PAUSE: play_pause(); break;
    case ACTION_LEFT: play_skip(-10); break;
    case ACTION_RIGHT: play_skip(10); break;
    case ACTION_UP: play_skip(60); break;
    case ACTION_DOWN: play_skip(-60); break;
    case ACTION_PAGE_UP: play_skip(-300); break;
    case ACTION_PAGE_DOWN: play_skip(300); break;
    case ACTION_FIRST: play_tenth(0); break;
    case ACTION_NUMBERS: osd_numbers(); return true;
    case ACTION_MENU:
        menu = 1;
        play_hold(true);
        osd_menu(menu);
        return true;
    case ACTION_QUIT: quit = true; return false;
    case ACTION_BACK: return false;
    default: return true;
    }
    osd_wake();
    return true;
}

static void watch(const char *path) {
    if (!play_start(path)) {
        menu_screen();
        menu_say("Can't play this. Is the firmware 0.44 or newer?", true);
        return;
    }
    menu = 0;
    osd_init();
    osd_wake();
    vsync = RIA.vsync;
    bool on = true;
    while (on && play.state != ENDED && play.state != FAILED) {
        uint8_t n = frames();
        if (n) {
            play_vsync(n); // First, as the frame has to change before the VGA begins to draw
            play_poll();
            on = act(input_read(n));
            osd_frame(n);
        } else {
            osd_draw();
        }
        play_poll();
        if (play.state == ENDED) play_poll(); // There may be another part
    }
    bool failed = play.state == FAILED;
    play_stop();
    menu_screen();
    menu_say(failed ? "Reading the movie failed" : "", failed);
}

// ---- The menu ----

static void folder_above(void) {
    static char left[MAX_NAME + 1];
    if (folder_up(left)) menu_folder(left);
}

static void choose(void) {
    static char path[MAX_PATH], name[MAX_NAME + 1];
    uint16_t i = menu_cursor();
    if (i >= folder_count) return;
    switch (folder_type(i)) {
    case ENTRY_UP: folder_above(); break;
    case ENTRY_FOLDER:
        if (folder_enter(i)) menu_folder(NULL);
        else menu_say("Can't open the folder", true);
        break;
    case ENTRY_MOVIE:
        strcpy(name, folder_name(i));
        menu_folder(name);
        if (path_join(path, folder_path, name)) watch(path);
        break;
    }
}

// A folder or a movie to begin with. Returns a movie to play, or NULL.
static const char *begin(int argc, char **argv) {
    static char path[MAX_PATH], whole[MAX_PATH];
    if (!getcwd(path, sizeof(path))) strcpy(path, "/");
    const char *name = NULL;
    if (argc > 1) {
        char *arg = argv[1];
        if (arg[0] == '/' || strchr(arg, ':')) {
            if (strlen(arg) < sizeof(whole)) strcpy(whole, arg);
        } else {
            path_join(whole, path, arg);
        }
        strcpy(path, whole);
        if (is_movie(whole)) {
            char *slash = strrchr(path, '/');
            if (slash) {
                name = strrchr(whole, '/') + 1;
                slash[slash == path || slash[-1] == ':'] = '\0'; // The top folder keeps its slash
            }
        }
    }
    bool found = folder_read(path) || folder_read("/");
    menu_folder(name);
    if (!found) menu_say("Can't read the folder", true);
    return name ? whole : NULL;
}

int main(int argc, char **argv) {
    text_init();
    input_init();
    menu_screen();
    const char *movie = begin(argc, argv);
    if (movie) {
        watch(movie);
    }
    vsync = RIA.vsync;
    while (!quit) {
        uint8_t n = frames();
        if (!n) {
            menu_draw();
            continue;
        }
        menu_frame(n);
        action_t action = menu_box(input_read(n));
        switch (action) {
        case ACTION_OK:
        case ACTION_PAUSE: choose(); break;
        case ACTION_BACK: folder_above(); break;
        case ACTION_QUIT: quit = true; break;
        default: menu_browse(action);
        }
    }
    return 0;
}

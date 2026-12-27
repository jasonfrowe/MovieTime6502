// Measures the drive, for choosing --bands and --rate in tools/movietime.py. Takes about a minute.
//   MovieBench [file]     any big file; the first .mtv here if there's none given
// The results are on the screen, and in BENCH.TXT beside the file.

#include <fcntl.h>
#include <rp6502.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define ATTR_PHI2_KHZ 0x01
#define ATTR_PCM_UNDERRUNS 0x0E
#define ATTR_CLK_RUN_MS 0x10

static int out = -1;

// Without this there are no arguments
void *__argv_mem(size_t size) {
    static char memory[512];
    return size <= sizeof(memory) ? memory : NULL;
}

static void say(const char *format, ...) {
    static char s[128];
    va_list args;
    va_start(args, format);
    int n = vsnprintf(s, sizeof(s), format, args);
    va_end(args);
    fputs(s, stdout);
    if (out >= 0) write(out, s, n);
}

static uint32_t ms(void) {
    return ria_attr_get(ATTR_CLK_RUN_MS);
}

static uint32_t file_size;

// Reads pieces one after the other, as playing does. sound: keeps the PCM: device busy too.
static void pieces(int file, const char *name, uint16_t size, uint32_t from, uint16_t count, int pcm) {
    static uint16_t slow[4]; // How many took over 30, 40, 80 and 150 ms
    static const uint8_t limit[4] = {30, 40, 80, 150};
    uint16_t most = 0, done = 0, gaps = 0;
    memset(slow, 0, sizeof(slow));
    if (from + (uint32_t)size * count > file_size) count = (file_size - from) / size;
    lseek(file, from, SEEK_SET);
    if (pcm >= 0) {
        write_xram(0, 4096, pcm);
        ria_attr_get(ATTR_PCM_UNDERRUNS);
    }
    uint32_t start = ms(), last = start;
    for (; done < count; ++done) {
        if (read_xram(0, size, file) != (int)size) break;
        uint32_t now = ms();
        uint16_t took = now - last;
        last = now;
        if (took > most) most = took;
        for (uint8_t i = 0; i < 4; ++i)
            if (took > limit[i]) ++slow[i];
        if (pcm >= 0) write_xram(0, 4096, pcm);
    }
    uint32_t all = last - start;
    if (pcm >= 0) {
        gaps = ria_attr_get(ATTR_PCM_UNDERRUNS);
        lseek(pcm, 0, SEEK_SET);
    }
    if (!all) all = 1;
    say("%-22s %5u x%4u %5lu KB/s  most %3u ms  >30:%u >40:%u >80:%u >150:%u", name, size, done,
        (unsigned long)((uint32_t)size * done / 1024 * 1000 / all), most, slow[0], slow[1], slow[2], slow[3]);
    if (pcm >= 0) say("  gaps %u", gaps);
    say("\n");
}

static void seeking(int file, const char *name, uint32_t from, uint32_t to) {
    lseek(file, from, SEEK_SET);
    read_xram(0, 512, file);
    uint32_t start = ms();
    lseek(file, to, SEEK_SET);
    uint32_t found = ms();
    read_xram(0, 19968, file);
    say("%-22s seek %3lu ms, and the read %3lu ms\n", name, (unsigned long)(found - start), (unsigned long)(ms() - found));
}

static const char *find_file(void) {
    static f_stat_t item;
    int dir = f_opendir("");
    if (dir < 0) dir = f_opendir(".");
    if (dir < 0) return NULL;
    bool found = false;
    while (!found && f_readdir(&item, dir) >= 0 && item.fname[0]) {
        uint8_t n = strlen(item.fname);
        found = item.fname[0] != '.' && n > 4 && (strcmp(item.fname + n - 4, ".mtv") == 0 || strcmp(item.fname + n - 4, ".MTV") == 0);
    }
    f_closedir(dir);
    return found ? item.fname : NULL;
}

int main(int argc, char **argv) {
    const char *name = argc > 1 ? argv[1] : find_file();
    int file = name ? open(name, O_RDONLY) : -1;
    if (file < 0) {
        puts("Give the name of a big file, or go to a folder with a .mtv");
        return 1;
    }
    out = open("BENCH.TXT", O_WRONLY | O_CREAT | O_TRUNC);
    file_size = lseek(file, 0, SEEK_END);
    say("MovieBench 1: %s, %lu KB, 6502 at %u kHz\n", name, (unsigned long)(file_size / 1024), (unsigned)ria_attr_get(ATTR_PHI2_KHZ));
    if (file_size < 4000000) say("Bigger than 4 MB would be better\n");

    pieces(file, "warm up", 19968, 0, 20, -1);
    pieces(file, "2 bands", 15872, 512, 200, -1);
    pieces(file, "3 bands", 19968, 512, 200, -1);
    pieces(file, "4 bands", 24064, 512, 200, -1);
    pieces(file, "not at a sector", 19968, 530, 200, -1);
    pieces(file, "small pieces", 2048, 512, 1000, -1);

    int pcm = open("PCM:24000,16,1", O_WRONLY);
    if (pcm >= 0) {
        xram0_set(0, 0, 4096);
        pieces(file, "3 bands and sound", 19968, 512, 600, pcm);
        uint32_t start = ms();
        for (uint16_t i = 0; i < 200; ++i) lseek(pcm, 0, SEEK_CUR);
        say("200 small calls take %lu ms\n", (unsigned long)(ms() - start));
        close(pcm);
    } else {
        say("No PCM: device. The firmware is too old for sound: it needs 0.47 or so\n");
    }

    uint32_t end = file_size - 40000 & ~511ul;
    seeking(file, "a bit ahead", 512, 512 + 240 * 19968ul < end ? 512 + 240 * 19968ul : end);
    seeking(file, "start to end", 512, end);
    seeking(file, "end to start", end, 512);
    seeking(file, "back a bit", end, end > 5000000 ? (end - 4792320) & ~511ul : 512);
    say("Done\n");
    if (out >= 0) {
        close(out);
        puts("This is also in BENCH.TXT");
    } else {
        puts("Couldn't write BENCH.TXT");
    }
    close(file);
    return 0;
}

cmake_minimum_required(VERSION 3.28)

include(${CMAKE_CURRENT_LIST_DIR}/tools/rp6502.cmake)

project(MovieTime C CXX ASM)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_executable(MovieTime)

# The names in src/xram.h must be even addresses.
rp6502_align(MovieTime "XRAM_.*")

# Made by MusicTime's tools/gen_art.py
rp6502_asset(MovieTime XRAM(XRAM_UI_FONT) images/ui_font.bin)
rp6502_asset(MovieTime title_font images/title_font.bin)
rp6502_asset(MovieTime help src/help.txt)

rp6502_executable(MovieTime DATA default RESET default)

target_sources(MovieTime PRIVATE
    src/main.c
    src/folder.c
    src/input.c
    src/menu.c
    src/movie.c
    src/osd.c
    src/play.c
    src/text.c
)
target_compile_options(MovieTime PRIVATE -Os -Wall -Wextra)

# Measures the drive
add_executable(MovieBench)
rp6502_executable(MovieBench DATA default RESET default)
target_sources(MovieBench PRIVATE src/bench.c)
target_compile_options(MovieBench PRIVATE -Os -Wall -Wextra)

# Tests, for ctest
foreach(name steady keys encoder)
    add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/${name}.py)
endforeach()
add_test(NAME compiler COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_flags.py $<TARGET_FILE:MovieTime>.elf)

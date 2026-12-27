#!/usr/bin/env python3
"""Looks for a bug of llvm-mos (seen in 24.0.0git, 6f3145d and 5421e27) in a program that's been built:

    ldx __rc3 / stx __rc2 / sty __rc3 / bne

A 16-bit value is tested against 0, and the `lda __rc3` that should come before the branch has been dropped. A store doesn't
set the flags, so the branch goes by the other byte. In C that's `if (x)`, for a uint16_t that was read from memory well before.

  tools/check_flags.py build/llvm-mos/release/MusicTime/MusicTime.elf [llvm-objdump]"""

import re
import subprocess
import sys
from pathlib import Path

STORES = ("stx", "sty", "sta")
LOADS = ("ldx", "ldy", "lda")


def main():
    objdump = sys.argv[2] if len(sys.argv) > 2 else Path.home() / ".rp6502/llvm-mos/bin/llvm-objdump"
    text = subprocess.run([objdump, "-d", "--no-show-raw-insn", sys.argv[1]], capture_output=True, text=True, check=True).stdout
    code = [m.groups() for m in re.finditer(r"^\s+([0-9a-f]+):\s+(\w+)(.*)$", text, re.M)]
    found = 0
    for i, (at, op, _) in enumerate(code):
        if op not in ("bne", "beq") or code[i - 1][1] not in STORES:
            continue
        # Back to what did set the flags. It's the bug if that was read from where the other half is now
        j = i - 1
        while code[j][1] in STORES:
            j -= 1
        load, store = code[j], code[i - 1]
        if load[1] in LOADS and load[1][2] != store[1][2] and load[2].split() and load[2].split(";")[0] == store[2].split(";")[0]:
            found += 1
            print(f"${at}: " + " / ".join((c[1] + c[2].split(";")[0]).replace("\t", " ").strip() for c in code[j:i + 1]))
    print(found, "suspicious branches")
    return found > 0


sys.exit(main())

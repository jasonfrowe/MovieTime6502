#!/usr/bin/env python3
"""Runs the tests, all at once. The ROM must have been built.

  tests/run.py [names]"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ["steady", "keys", "encoder", "compiler"]


def run(name):
    cmd = [ROOT / "tools/check_flags.py", ROOT / "build/llvm-mos/release/MovieTime/MovieTime.elf"] if name == "compiler" else [ROOT / f"tests/{name}.py"]
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=300)
    print("ok  " if r.returncode == 0 else "FAIL", name, flush=True)
    return "" if r.returncode == 0 else f"\n== {name}\n{r.stdout}{r.stderr}"


with ThreadPoolExecutor(4) as pool:
    failed = "".join(pool.map(run, sys.argv[1:] or TESTS))
print(failed)
sys.exit(bool(failed))

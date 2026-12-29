"""Raise the GRASP and LIFT time budgets of TwoCubeStackConfig.

GRASP 160 -> 260 steps (room for the edge-alignment rotation before closing)
LIFT  500 -> 700 steps

Usage:
    python patch_budgets.py            # apply
    python patch_budgets.py --revert   # restore backup
"""

from __future__ import annotations

import argparse
import py_compile
import shutil
from pathlib import Path

TARGET = Path("task/two_cube_stack.py")
BACKUP = Path("task/two_cube_stack.py.bak_prebudget")

CHANGES = [
    ("    grasp_max_steps: int = 160\n", "    grasp_max_steps: int = 260\n"),
    ("    lift_max_steps: int = 500\n", "    lift_max_steps: int = 700\n"),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revert", action="store_true")
    args = parser.parse_args()

    if args.revert:
        if not BACKUP.exists():
            print("no backup at %s" % BACKUP)
            return 1
        shutil.copy2(BACKUP, TARGET)
        print("reverted %s (%d bytes)" % (TARGET, TARGET.stat().st_size))
        return 0

    if BACKUP.exists():
        print("backup already exists, refusing to re-apply: %s" % BACKUP)
        return 1

    text = TARGET.read_text(encoding="utf-8")
    for old, new in CHANGES:
        if text.count(old) != 1:
            raise SystemExit("anchor %r found %d times, expected 1" % (old.strip(), text.count(old)))
        text = text.replace(old, new, 1)

    shutil.copy2(TARGET, BACKUP)
    TARGET.write_text(text, encoding="utf-8")
    py_compile.compile(str(TARGET), doraise=True)
    print("patched %s (%d bytes), backup %s" % (TARGET, TARGET.stat().st_size, BACKUP))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

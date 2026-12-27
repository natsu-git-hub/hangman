#!/usr/bin/env python3
"""Rebuild words.txt from the SCOWL word list.

Usage:
    python3 make_wordlist.py /path/to/scowl-2020.12.07/final

Takes the english-words.10, .20 and .35 lists (the ~37k most common SCOWL
words), keeps lowercase a-z words of length 3-12, and writes them sorted
to words.txt.
"""

import re
import sys
from pathlib import Path

SIZES = (10, 20, 35)
WORD_RE = re.compile(r"[a-z]{3,12}")


def main():
    src = Path(sys.argv[1])
    words = set()
    for size in SIZES:
        path = src / f"english-words.{size}"
        for line in path.read_text(encoding="latin-1").splitlines():
            w = line.strip()
            if WORD_RE.fullmatch(w):
                words.add(w)
    out = Path(__file__).with_name("words.txt")
    out.write_text("\n".join(sorted(words)) + "\n")
    print(f"wrote {len(words)} words to {out}")


if __name__ == "__main__":
    main()

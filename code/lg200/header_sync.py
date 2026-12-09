#!/usr/bin/env python3
"""Keep pseudocode headers in sync with the catalog's verification notes.

Each header starts with its C++ identifier and the first line of the row's
verification_notes. The public description is edited independently.

  python3 header_sync.py --check     report drift (exit 1 if any)
  python3 header_sync.py             rewrite the drifting lines from the rows

Only lines beginning "// <mnemonic> --" are ever touched, so a comment written in some
other shape is left alone rather than clobbered.
"""
from __future__ import annotations

import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TSV = HERE.parent / "lg200-instructions.tsv"


def load():
    rows = {}
    for r in csv.DictReader(TSV.open(), delimiter="\t"):
        rows[r["mnemonic"]] = r
    return rows


def first_line(desc: str) -> str:
    # the header quotes exactly the tsv's first line; strip the literal \n markers
    return desc.replace("\\n", "\n").split("\n")[0].strip()


def main(argv) -> int:
    check_only = argv == ["--check"]
    rows = load()
    drift = []
    for mnemonic, r in rows.items():
        symbol = mnemonic.replace(".", "_")
        path = HERE / (symbol + ".h")
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        if not lines:
            continue
        prefix = "// " + symbol + " -- "
        if not lines[0].startswith(prefix):
            continue
        want = prefix + first_line(r["verification_notes"])
        have = lines[0].rstrip("\n")
        if have == want:
            continue
        drift.append(mnemonic)
        if not check_only:
            lines[0] = want + "\n"
            path.write_text("".join(lines), encoding="utf-8")
    if check_only:
        print("headers out of step with their rows: %d" % len(drift))
        for m in drift:
            print("   " + m)
        return 1 if drift else 0
    print("headers rewritten: %d" % len(drift))
    for m in drift:
        print("   " + m)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

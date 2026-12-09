#!/usr/bin/env python3
"""Where the instruction pages say UNRESOLVED, and whether each one is still open.

The manual treats UNRESOLVED as a claim: a property the page could not
establish.  A page also uses the word to record that a question WAS open and how
it was settled ("the literal field was UNRESOLVED.  Measured: ..."), which is the
opposite claim and must not be counted as a work item.  Nothing in the tree
distinguished the two, so this inventory does: it reads every instruction page
(.h and .cpp) and every description cell, keeps the sentence around each mention,
and sorts it into open, closed and narrative.

  python3 unresolved_inventory.py              grouped summary
  python3 unresolved_inventory.py --tsv out    one row per mention
  python3 unresolved_inventory.py --open       only the open ones

A group is a family of rows that share a mechanism, because that is the unit a
campaign can settle: one experiment answers a whole group, and the rows inside it
do not need separate ones.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TSV = ROOT.parent / "lg200-instructions.tsv"

SENTENCE = re.compile(r"(?<=[.!?])\s+")
CLOSED = re.compile(
    r"\b(?:was|were|had been|has been|once)\s+UNRESOLVED"
    r"|UNRESOLVED\s*[.;:,]?\s*(?:Measured|measured|Now measured)"
    r"|UNRESOLVED[^.]{0,60}\b(?:measured|established|settled|resolved)\b", re.I)

GROUPS = (
    (re.compile(r"^(gather|samp)"), "texture fetch and sample",
     "the window the fetch reads is launch state (descriptor, plane, sampler)"),
    (re.compile(r"^load_sm_matrix_"), "shared-memory matrix read",
     "the matrix file is persistent cross-run state and its plane/lane layout is unread"),
    (re.compile(r"^(load|store)_v_(buff|flat)_fmt"), "formatted access",
     "the element format lives in a descriptor or an instruction field the carrier does not stage"),
    (re.compile(r"^(load|store)_v_tex|^getlod|^getresinfo"), "texture window query",
     "the fetch reads window state rather than the staged texels"),
    (re.compile(r"^atomic_|^load_|^store_"), "memory access",
     "the access names a memory window the carrier cannot stage"),
    (re.compile(r"^v_interp|^v_emit|^v_movindex|^s_movindex|^getpc|^getreg"),
     "launch and stage state", "the value is produced by the launch or a prior stage"),
    (re.compile(r"^v_cmp|^s_cmp|^v_add|^v_sub|^v_mul|^v_fma|^v_dp4a|^v_mbcnt"),
     "arithmetic result", "the model and the hardware disagree on a value"),
)


# What settles an entry.  A group maps to the instrument that answers its rows,
# and that is the only order a campaign can work in: the same experiment answers
# the whole group, so the rows inside it never need separate ones.
#
#   cpu-case      a boundary of a pure value operand: the case model already
#                 stages it, so the answer is a vector, not a submission.
#   hardware      needs a real submission - a memory window, a fault, a mask.
#   launch-state  needs a launch state the runner cannot build (descriptor,
#                 persistent file, stage-produced value).
#   encoding      needs an assembler or a decoder experiment, not execution.
# A sentence can name its own instrument: a question about what a field means or
# where an opcode sits is answered by an assembler or a decoder, not by running
# the instruction, whatever family the row belongs to.
# Deliberately narrow: "field" and "format" appear in almost every boundary
# sentence, and a sentence that merely names a field is not a question about
# where it sits.  These are the words that name the instrument itself.
ENCODING_WORDS = re.compile(
    r"\b(?:encoding|opcode|assembler|decoder|decode|bit position)\b", re.I)

SETTLE = {
    "texture fetch and sample": "launch-state",
    "shared-memory matrix read": "launch-state",
    "formatted access": "launch-state",
    "texture window query": "launch-state",
    "launch and stage state": "launch-state",
    "memory access": "hardware",
    "arithmetic result": "cpu-case",
    "other": "cpu-case",
}


def group_of(mnemonic: str):
    for pattern, name, why in GROUPS:
        if pattern.search(mnemonic.replace(".", "_")):
            return name, why
    return "other", "no family claimed it"


def sentences(text: str):
    flat = text.replace("\\n", " ").replace("\n", " ")
    return [s.strip() for s in SENTENCE.split(flat) if s.strip()]


def scan():
    rows = defaultdict(list)
    with open(TSV, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rows[row["mnemonic"]] = row
    out = []
    for mnemonic in sorted(rows):
        sources = []
        desc = rows[mnemonic].get("verification_notes") or ""
        if "UNRESOLVED" in desc:
            sources.append(("description", desc))
        for suffix in (".h", ".cpp"):
            path = ROOT / (mnemonic.replace(".", "_") + suffix)
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            if "UNRESOLVED" in text:
                sources.append((suffix.lstrip("."), text))
        for where, text in sources:
            for sentence in sentences(text):
                if "UNRESOLVED" not in sentence:
                    continue
                kind = "closed" if CLOSED.search(sentence) else (
                    "open" if re.search(r"\b(?:is|remains|stays)\s+UNRESOLVED",
                                        sentence) or "Whether" in sentence
                    else "narrative")
                out.append({"mnemonic": mnemonic, "where": where, "kind": kind,
                            "group": group_of(mnemonic)[0], "text": sentence,
                            "settle": ""})
    return rows, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv")
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    rows, mentions = scan()
    if args.open:
        mentions = [m for m in mentions if m["kind"] == "open"]

    per_group = defaultdict(lambda: Counter())
    for m in mentions:
        m["settle"] = ("encoding" if ENCODING_WORDS.search(m["text"])
                       else SETTLE.get(m["group"], "cpu-case"))
        per_group[m["group"]][m["kind"]] += 1
    rows_per_group = defaultdict(set)
    for m in mentions:
        rows_per_group[m["group"]].add(m["mnemonic"])

    print("instructions: %d, mentions of UNRESOLVED: %d" % (len(rows), len(mentions)))
    print("%-32s %-12s %5s %5s %5s %5s"
          % ("group", "settled by", "open", "closed", "narr", "rows"))
    for group in sorted(per_group, key=lambda g: -per_group[g]["open"]):
        c = per_group[group]
        print("%-32s %-12s %5d %5d %5d %5d"
              % (group, SETTLE.get(group, "cpu-case"), c["open"], c["closed"],
                 c["narrative"], len(rows_per_group[group])))
    print()
    by_settle = Counter(m["settle"] for m in mentions
                        if m["kind"] == "open")
    print("open mentions by instrument:")
    for name, n in by_settle.most_common():
        print("  %-14s %d" % (name, n))
    print()
    print("open mentions by mnemonic:")
    by_row = defaultdict(list)
    for m in mentions:
        if m["kind"] == "open":
            by_row[m["mnemonic"]].append(m["where"])
    for mnemonic in sorted(by_row):
        print("  %-28s %s" % (mnemonic, ",".join(sorted(set(by_row[mnemonic])))))
    if args.tsv:
        with open(args.tsv, "w", encoding="utf-8") as f:
            f.write("mnemonic\tgroup\tsettle\twhere\tkind\ttext\n")
            for m in mentions:
                f.write("%s\t%s\t%s\t%s\t%s\t%s\n"
                        % (m["mnemonic"], m["group"], m["settle"], m["where"],
                           m["kind"], m["text"].replace("\t", " ")))
        print("\n-> %s" % args.tsv)
    return 0


if __name__ == "__main__":
    sys.exit(main())

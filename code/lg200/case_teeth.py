#!/usr/bin/env python3
"""Do the case vectors actually tell the stated rule from its neighbours?

run_cases.py answers a weaker question than it looks: every vector agrees with
the oracle.  A vector whose expected value is the same under a *wrong* reading
proves nothing about that reading, and the suite cannot notice - both the model
and the vector are wrong in the same direction, or the vector simply never
reaches the value where the two readings diverge.

This is the same idea as mutation_check.py, one level down: that tool breaks a
check to prove the check has teeth, this one breaks a RULE to prove the case set
does.  Each entry below is a plausible misreading of a row - the operand order
swapped, a shift count not masked, a fill value off by one - written as a
function from the case's input words to the result words it would produce.  If
that function reproduces the expected words of every case, the cases cannot
distinguish the rule from the misreading and the entry is reported.

    python3 case_teeth.py              every case (hand vectors + generated grid)
    python3 case_teeth.py --hand-only  the reviewed vectors alone
    python3 case_teeth.py --row v_bfi_b32

A survivor is not automatically a defect in the row: it may be a misreading
nobody would make.  It is a hole in the evidence, and the fix is a case at the
value where the two readings part, not a weaker entry here.
"""
from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cases import parse_case_files  # noqa: E402

ROOT = Path(__file__).resolve().parent
HEX = re.compile(r"0[xX][0-9a-fA-F]+")


def words(text):
    return [int(w, 16) for w in HEX.findall(text or "")]


def mask32(x):
    return x & 0xFFFFFFFF


def joined(lo, hi):
    return (hi << 32) | lo


# --- the misreadings -------------------------------------------------------
#
# One function per entry: (inputs) -> the result words the misreading produces.
# Keep each one a MINIMAL deviation from the row's own body, so a kill says
# something about that one decision.


def bfe_u32(a, offset, width, mask_width=True, mask_offset=True):
    o = offset & 31 if mask_offset else offset
    w = width & 31 if mask_width else width
    if w == 0:
        return 0
    if w >= 32:
        return mask32(a >> o) if o < 32 else 0
    return (a >> o) & ((1 << w) - 1) if o < 32 else 0


def bfe_i32(a, offset, width, arithmetic=True, mask_width=True):
    o = offset & 31
    w = width & 31 if mask_width else width
    if w == 0:
        return 0
    if w >= 32:
        return mask32(a)
    if arithmetic:
        sa = a - (1 << 32) if a & 0x80000000 else a
        ext = mask32(sa >> o) & ((1 << w) - 1)
    else:
        ext = (a >> o) & ((1 << w) - 1)
    if ext & (1 << (w - 1)):
        return mask32(ext | ~((1 << w) - 1))
    return ext


def bfm(width, offset, mask_width=True, mask_offset=True):
    w = width & 31 if mask_width else width
    o = offset & 31 if mask_offset else offset
    if w >= 32:
        ones = 0xFFFFFFFF
    else:
        ones = (1 << w) - 1 if w else 0
    return mask32(ones << o) if o < 32 else 0


def bitalign(lo, hi, n, bits=5):
    return mask32(joined(lo, hi) >> (n & ((1 << bits) - 1)))


def bytealign(lo, hi, n, bits=2):
    return mask32(joined(lo, hi) >> ((n & ((1 << bits) - 1)) * 8))


def byteperm(lo, hi, sel, high_fill=0xFF, low_fill=0x00, wrap=False):
    j = joined(lo, hi)
    out = 0
    for i in range(4):
        idx = (sel >> (8 * i)) & 0xFF
        if idx < 8:
            v = (j >> (8 * idx)) & 0xFF
        elif wrap:
            v = (j >> (8 * (idx & 7))) & 0xFF
        elif idx < 13:
            v = low_fill
        else:
            v = high_fill
        out |= v << (8 * i)
    return out


def bfrev_bits(a):
    out = 0
    for i in range(32):
        out = (out << 1) | ((a >> i) & 1)
    return out


def bfrev_bytes(a):
    return int.from_bytes(a.to_bytes(4, "little"), "big")


def bfi(mask, insert, base, order="mask-insert-base", op="select"):
    if order == "insert-mask-base":
        mask, insert = insert, mask
    elif order == "mask-base-insert":
        insert, base = base, insert
    if op == "or":
        return mask32((mask & insert) | base)
    return mask32((mask & insert) | (~mask & base))


MUTANTS = [
    ("v_bfi.b32", "sources 0 and 1 swapped", lambda w: [bfi(w[0], w[1], w[2], "insert-mask-base")]),
    ("v_bfi.b32", "inserted and base swapped", lambda w: [bfi(w[0], w[1], w[2], "mask-base-insert")]),
    ("v_bfi.b32", "OR instead of select", lambda w: [bfi(w[0], w[1], w[2], op="or")]),
    ("v_bfe.u32", "offset not masked", lambda w: [bfe_u32(w[0], w[1], w[2], mask_offset=False)]),
    ("v_bfe.u32", "width not masked", lambda w: [bfe_u32(w[0], w[1], w[2], mask_width=False)]),
    ("v_bfe.i32", "logical shift", lambda w: [bfe_i32(w[0], w[1], w[2], arithmetic=False)]),
    ("v_bfe.i32", "width not masked", lambda w: [bfe_i32(w[0], w[1], w[2], mask_width=False)]),
    ("s_bfe.u32", "offset not masked", lambda w: [bfe_u32(w[0], w[1], w[2], mask_offset=False)]),
    ("s_bfe.u32", "width not masked", lambda w: [bfe_u32(w[0], w[1], w[2], mask_width=False)]),
    ("s_bfe.i32", "logical shift", lambda w: [bfe_i32(w[0], w[1], w[2], arithmetic=False)]),
    ("v_bfm.b32", "width not masked", lambda w: [bfm(w[0], w[1], mask_width=False)]),
    ("v_bfm.b32", "offset not masked", lambda w: [bfm(w[0], w[1], mask_offset=False)]),
    ("s_bfm.b32", "width not masked", lambda w: [bfm(w[0], w[1], mask_width=False)]),
    ("v_bitalign.b32", "count masked to four bits", lambda w: [bitalign(w[0], w[1], w[2], 4)]),
    ("v_bytealign.b32", "count masked to three bits", lambda w: [bytealign(w[0], w[1], w[2], 3)]),
    ("v_byteperm.b32", "out-of-range bytes all fill 0xff", lambda w: [byteperm(w[0], w[1], w[2], low_fill=0xFF)]),
    ("v_byteperm.b32", "out-of-range bytes wrap into the source", lambda w: [byteperm(w[0], w[1], w[2], wrap=True)]),
    ("v_bfrev.b32", "byte reversal instead of bit reversal", lambda w: [bfrev_bytes(w[0])]),
    ("s_bfrev.b32", "byte reversal instead of bit reversal", lambda w: [bfrev_bytes(w[0])]),
]


# --- the wave rows ---------------------------------------------------------
#
# bperm, perm, v2s, firstv2s, s2v and threadid read or write a WHOLE WAVE, so
# their cases carry one word per lane per source.  The layout is the one their
# .h states: the per-lane source tables, then the mask, then the destination's
# previous words.  Each misreading below moves a single decision - which lane
# the index names, who wins a conflict, what an unaimed lane keeps.
LANES = 8


def split_wave(ins, tables, tail_words):
    """(per-lane tables, tail) from a flat case, per the row's .h layout."""
    tables_out = []
    pos = 0
    for _ in range(tables):
        tables_out.append(list(ins[pos:pos + LANES]))
        pos += LANES
    return tables_out, list(ins[pos:pos + tail_words])


def bperm_wave(ins, drop_low=True, mask_five=True, miss_zero=True):
    (a, sel), tail = split_wave(ins, 2, 1 + LANES)
    mask, prev = tail[0], tail[1:]
    d = []
    for l in range(LANES):
        if drop_low:
            idx = ((sel[l] >> 2) & 31) if mask_five else (sel[l] >> 2)
        else:
            idx = sel[l] & 31
        if idx < LANES:
            v = a[idx]
        else:
            v = 0 if miss_zero else a[idx % LANES]
        d.append(v if (mask >> l) & 1 else prev[l])
    return d


def perm_wave(ins, highest=True, unaimed_base=True, gate_target=True):
    (a, sel), tail = split_wave(ins, 2, 1 + LANES)
    mask, prev = tail[0], tail[1:]
    base = a[0] if (unaimed_base and (mask >> 0) & 1) else 0
    d = [base if (mask >> l) & 1 else prev[l] for l in range(LANES)]
    for l in (range(LANES) if highest else range(LANES - 1, -1, -1)):
        t = (sel[l] >> 2) & 31
        if not (mask >> l) & 1 or t >= LANES:
            continue
        if gate_target and not (mask >> t) & 1:
            continue
        d[t] = a[l]
    return d


def v2s_wave(ins, lowest=True, mask_five=True, miss_zero=True):
    (a, sel), tail = split_wave(ins, 2, 2)
    mask, prev = tail[0], tail[1]
    for l in (range(LANES) if lowest else range(LANES - 1, -1, -1)):
        if not (mask >> l) & 1:
            continue
        t = (sel[l] & 31) if mask_five else sel[l]
        if t >= LANES:
            return [0 if miss_zero else a[t % LANES]]
        return [a[t]]
    return [prev]


def firstv2s_wave(ins, respect_mask=True, empty_is_prev=True, miss_zero=True):
    (a,), tail = split_wave(ins, 1, 2)
    mask, prev = tail[0], tail[1]
    if not respect_mask:
        return [a[0]]
    for l in range(32):
        if (mask >> l) & 1:
            if l < LANES:
                return [a[l]]
            return [0 if miss_zero else a[l % LANES]]
    return [prev] if empty_is_prev else [0]


def s2v_wave(ins, from_lane=None, sel_bits=5, wrap=False):
    (a,), tail = split_wave(ins, 1, 1 + LANES)
    sel, prev = tail[0], tail[1:]
    t = sel & ((1 << sel_bits) - 1)
    d = list(prev)
    if t < LANES:
        d[t] = a[0] if from_lane == 0 else a[t]
    elif wrap:
        d[t % LANES] = a[t % LANES]
    return d


def threadid_wave(ins, respect_mask=True, wave_base=0):
    _, tail = split_wave(ins, 0, 1 + LANES)
    mask, prev = tail[0], tail[1:]
    d = []
    for l in range(LANES):
        if respect_mask and not (mask >> l) & 1:
            d.append(prev[l])
        else:
            d.append(l + wave_base)
    return d


MUTANTS += [
    ("v_bperm.sm.b32", "byte address low bits kept", lambda w: bperm_wave(w, drop_low=False)),
    ("v_bperm.sm.b32", "index not masked to five bits", lambda w: bperm_wave(w, mask_five=False)),
    ("v_bperm.sm.b32", "out-of-wave index reads lane zero", lambda w: bperm_wave(w, miss_zero=False)),
    ("v_perm.sm.b32", "conflict resolved to the lowest lane", lambda w: perm_wave(w, highest=False)),
    ("v_perm.sm.b32", "unaimed lanes keep their own word", lambda w: perm_wave(w, unaimed_base=False)),
    ("v_perm.sm.b32", "target lane's mask bit ignored", lambda w: perm_wave(w, gate_target=False)),
    ("v_v2s.b32", "highest active lane names", lambda w: v2s_wave(w, lowest=False)),
    ("v_v2s.b32", "selector not masked to five bits", lambda w: v2s_wave(w, mask_five=False)),
    ("v_v2s.b32", "out-of-wave selector wraps", lambda w: v2s_wave(w, miss_zero=False)),
    ("v_firstv2s.b32", "mask ignored, lane zero supplies", lambda w: firstv2s_wave(w, respect_mask=False)),
    ("v_firstv2s.b32", "empty mask writes zero", lambda w: firstv2s_wave(w, empty_is_prev=False)),
    ("v_firstv2s.b32", "out-of-wave bit reads lane zero", lambda w: firstv2s_wave(w, miss_zero=False)),
    ("v_s2v.b32", "value taken from lane zero", lambda w: s2v_wave(w, from_lane=0)),
    ("v_s2v.b32", "selector masked to four bits", lambda w: s2v_wave(w, sel_bits=4)),
    ("v_s2v.b32", "out-of-wave selector wraps", lambda w: s2v_wave(w, wrap=True)),
    ("v_threadid.u32", "excluded lanes written too", lambda w: threadid_wave(w, respect_mask=False)),
    ("v_threadid.u32", "identifiers carry a wave base", lambda w: threadid_wave(w, wave_base=32)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand-only", action="store_true")
    ap.add_argument("--row")
    args = ap.parse_args()

    mnemonics, cases = parse_case_files(ROOT)
    known = set(mnemonics)
    by = collections.defaultdict(list)
    for c in cases:
        if args.hand_only and c.id.startswith("gen"):
            continue
        by[c.mnemonic].append(c)

    bad = 0
    for mnemonic, rule, model in MUTANTS:
        if args.row and mnemonic != args.row:
            continue
        if mnemonic not in known:
            print("MISSING  %s is not an instruction row" % mnemonic)
            bad += 1
            continue
        rows = by.get(mnemonic, [])
        if not rows:
            print("NO CASES %s: %s cannot be tested" % (mnemonic, rule))
            bad += 1
            continue
        killer = None
        for c in rows:
            ins = words(c.inputs)
            exp = words(c.expected)
            try:
                got = model(ins)
            except (IndexError, ValueError):
                continue
            if len(got) != len(exp):
                killer = (c.id, "arity")
                break
            if got != exp:
                killer = (c.id, "%s != %s" % ([hex(v) for v in got],
                                              [hex(v) for v in exp]))
                break
        if killer is None:
            print("SURVIVED %-18s %s  (%d cases cannot tell)" % (mnemonic, rule, len(rows)))
            bad += 1
        else:
            print("killed   %-18s %-40s by %s" % (mnemonic, rule, killer[0]))
    print("case_teeth: %d mutants, %d survive%s"
          % (sum(1 for m, _r, _f in MUTANTS if not args.row or m == args.row), bad,
             " (hand vectors only)" if args.hand_only else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Turn the rdbdest probe's table into a verdict.

Reads the runner's output (a file argument or stdin) and prints, per arm, which
candidate model the measured word is consistent with.  The arms are fixed by the
builder in envelope.cpp; keep the two in step.
"""
import re, sys

ARMS = {
    'add-s10':       'carry base = ordinary scalar s10',
    'add-p1':        'carry base = mask register p1',
    'add-s6-ctl':    'carry base = s6 (the established control)',
    'cmp-eq0-s5':    'compare -> ordinary scalar, only lane 0 true',
    'cmp-eq31-s5':   'compare -> ordinary scalar, only lane 31 true',
    'cmp-eq31-p1':   'compare -> mask register (control)',
    'cmp-lt16-s5':   'compare -> ordinary scalar, s4(=16) < lane -> lanes 17..31',
    'cmp-eq31-half': 'compare -> ordinary scalar under p0 = low half',
}

def verdict(arm, word):
    if word == 0xdeadbeef:
        return 'NOT WRITTEN (sentinel intact)'
    if arm.startswith('add-'):
        return 'per-lane bitmap' if word == 0xfffffffe else 'other 0x%08x' % word
    if arm == 'cmp-eq0-s5':
        return 'per-lane bitmap' if word == 0x1 else ('fixed 0x0000ffff' if word == 0xffff else 'other 0x%08x' % word)
    if arm in ('cmp-eq31-s5', 'cmp-eq31-p1'):
        return 'per-lane bitmap' if word == 0x80000000 else ('fixed 0x0000ffff' if word == 0xffff else 'other 0x%08x' % word)
    if arm == 'cmp-lt16-s5':
        return 'per-lane bitmap (0xfffe0000)' if word == 0xfffe0000 else 'other 0x%08x' % word
    if arm == 'cmp-eq31-half':
        return 'gated by p0' if word == 0 else ('not gated' if word == 0x80000000 else 'other 0x%08x' % word)
    return '?'

text = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
rows = []
for line in text.splitlines():
    m = re.match(r'^(\S+)\t0x([0-9a-fA-F]{8})\t0x([0-9a-fA-F]{8})$', line.strip())
    if m: rows.append((m.group(1), int(m.group(2), 16), int(m.group(3), 16)))
if not rows:
    print('no arm rows found'); raise SystemExit(2)
print('%-16s %-10s %-10s %-24s %s' % ('arm', 'dest', 'p0', 'reading', 'what'))
for arm, dest, p0 in rows:
    print('%-16s 0x%08x 0x%08x %-24s %s' % (arm, dest, p0, verdict(arm, dest), ARMS.get(arm, '?')))